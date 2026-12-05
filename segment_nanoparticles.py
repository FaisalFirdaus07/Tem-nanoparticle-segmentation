#!/usr/bin/env python3
"""
Segmentation of nanoparticles (NPs) in TEM images with conventional image processing.

No machine learning and no deep learning: every step is a classical filter, threshold or
morphological operator. The few parameters are expressed relative to the particle size,
which is measured on each image, so the same settings work for small and large particles.

What the script does (project requirements):
    1. loads a set of images,
    2. segments every FULL particle (particles cut by the image border are ignored),
    3. displays the segmentation results,
    4. computes DICE, IoU and Hausdorff distance against the ground-truth masks.

Pipeline (one image at a time; D = particle diameter measured on the image):
    1. Scale bar and its label burnt into the image: detected (perfectly flat, extreme grey
       level) and filled with the surrounding background (inpainting).
    2. Illumination flattening: subtract a large median-filtered background and divide by the
       robust background-noise standard deviation -> "contrast" image, particles > 0.
    3. Particle diameter D from a gamma-normalised Laplacian-of-Gaussian scale-space with an
       SNR gate (rejects the grain of the carbon support film).
    4. Detection: Gaussian smoothing (sigma = 0.1 D), hysteresis threshold (2.5 / 1.5 noise std).
    5. Clean-up: hole filling and morphological opening (radius 0.06 D).
    6. Touching particles: watershed on the distance map with h-maxima markers (h = 0.3 D).
    7. Object filter: area 0.3-20 x typical particle area, solidity >= 0.8,
       eccentricity <= 0.9, mean contrast >= 2 noise std.
    8. Boundary tightening: every particle is eroded by 0.06 D.
    9. Particles touching the image border (clipped) or the scale bar are removed.
   10. DICE, IoU and Hausdorff distance (same definitions as the course's evaluation script).

Usage (run from the project folder):
    python segment_nanoparticles.py
        -> images/ + masks/  ->  results/ (masks, overlays, metrics.csv), then shows the viewer
    python segment_nanoparticles.py --images path/to/TEM39 --masks path/to/gt/TEM39 --out results_TEM39
    python segment_nanoparticles.py --no-show          (batch mode, nothing is displayed)

    Masks for an external evaluation script (one sub-folder per test set):
    python segment_nanoparticles.py --images TEST/TEM39 --masks GT/TEM39 --out out_TEM39 --pred-dir Masks/TEM39

Viewer keys: right arrow / n = next image, left arrow / p = previous image, q = quit.
"""

import os
import sys


def _thread_arg(default=4):
    """Read --threads before numpy/OpenCV are imported (thread pools are created at import)."""
    for i, arg in enumerate(sys.argv):
        if arg == "--threads" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if arg.startswith("--threads="):
            return arg.split("=", 1)[1]
    return str(default)


_THREADS = _thread_arg()
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, _THREADS)

import argparse
import csv
import re
import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


# ----------------------------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------------------------
@dataclass
class Params:
    # Particle-size estimation: gamma-normalised Laplacian of Gaussian (sigmas in input pixels)
    log_min_sigma: float = 2.0
    log_max_sigma: float = 48.0
    log_num_sigma: int = 18
    log_gamma: float = 1.3  # scale normalisation exponent (1.0 = classical sigma^2)
    log_min_snr: float = 4.0  # a blob must stand 4 noise std above the LoG noise at its scale
    size_factor: float = 2.5  # diameter = size_factor * selected sigma (2*sqrt(4-2*gamma)=2.37 for an ideal disk)
    # Illumination flattening: median filter window, as a fraction of the smaller image side
    bg_window_frac: float = 0.30
    # Detection: Gaussian smoothing matched to the particle size + hysteresis threshold
    smooth_frac: float = 0.10  # sigma = smooth_frac * particle diameter
    thr_high: float = 2.5  # seed level, in background-noise standard deviations
    thr_low: float = 1.5  # growth level, in background-noise standard deviations
    open_frac: float = 0.06  # opening radius = open_frac * particle diameter
    # Watershed splitting of touching particles
    split_h_frac: float = 0.30  # h-maxima depth = split_h_frac * particle diameter (coarse split)
    # Optional finer split for blobs the coarse split cannot explain (0 = off). Tested with
    # 0.10 and 0.15: more particles are found but most are not annotated, so DICE drops.
    split_fine_frac: float = 0.0
    # Object filters (single, complete particles only)
    min_area_frac: float = 0.3  # x typical particle area (rejects noise specks)
    max_area_frac: float = 20.0  # x typical particle area (rejects large aggregates only)
    min_solidity: float = 0.80
    max_eccentricity: float = 0.90
    min_mean_contrast: float = 2.0  # mean smoothed contrast inside the object (noise units)
    # Boundary tightening: per-particle erosion compensating the outward bias of the smoothing
    shrink_frac: float = 0.06  # erosion radius = shrink_frac * particle diameter


# ----------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------
def natural_key(text):
    """Sort 'img_2' before 'img_10'."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def limit_cpu_priority():
    """Lower the process priority so the computer stays responsive while images are processed."""
    try:
        import psutil

        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
        return
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass


def to_gray_u8(img):
    """Convert any loaded image to a 2-D uint8 grey-level array."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY if img.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
    if img.dtype != np.uint8:
        img = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def disk(radius):
    radius = max(1, int(round(radius)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def robust_noise_sigma(x):
    """Noise standard deviation of the background.

    Particles are positive in x, so only the half of the distribution below the median
    (pure background) is used: sigma = 1.4826 * median(|x - median|) on that half.
    """
    med = float(np.median(x))
    below = x[x < med]
    if below.size < 100:
        return float(x.std()) + 1e-6
    return 1.4826 * float(np.median(med - below)) + 1e-6


def weighted_median(values, weights):
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cum, 0.5 * cum[-1])])


# ----------------------------------------------------------------------------------------------
# Pipeline steps
# ----------------------------------------------------------------------------------------------
def find_burnt_in_annotations(img):
    """Mask of the scale bar and its label ('50 nm', '100 nm') burnt into some images.

    The bar and the text are perfectly flat (local standard deviation ~0) and drawn with an
    extreme grey level (black <= 2 or white >= 253), whereas real particles always carry
    noise texture. Saturated particle cores can also be flat, so the scale bar itself is
    located first (a long, thin, horizontal flat line); then only flat regions with exactly
    the same grey level that lie next to the bar (the label) are masked, plus a margin for
    anti-aliasing.
    """
    h, w = img.shape
    f = img.astype(np.float32)
    mean = cv2.blur(f, (5, 5))
    var = cv2.blur(f * f, (5, 5)) - mean * mean
    seed = ((var <= 16.0) & ((img <= 2) | (img >= 253))).astype(np.uint8)
    if seed.sum() < 50:
        return np.zeros(img.shape, bool)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
    x0s, y0s = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_TOP]
    widths, heights = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    bars = [i for i in range(1, n) if widths[i] >= 8 * heights[i] and widths[i] >= 0.05 * w]
    if not bars:
        return np.zeros(img.shape, bool)
    keep = np.zeros(n, bool)
    for b in bars:
        level = int(np.median(img[lab == b]))
        bw = widths[b]
        rx0, rx1 = x0s[b] - 0.1 * bw, x0s[b] + 1.8 * bw  # label region around the bar
        ry0, ry1 = y0s[b] - 0.8 * bw, y0s[b] + heights[b] + 0.8 * bw
        for i in range(1, n):
            inside = (x0s[i] >= rx0 and x0s[i] + widths[i] <= rx1 and y0s[i] >= ry0 and y0s[i] + heights[i] <= ry1)
            if inside and stats[i, cv2.CC_STAT_AREA] >= 15 and abs(int(np.median(img[lab == i])) - level) <= 3:
                keep[i] = True
    # Margin: anti-aliasing plus the dark outline drawn around white labels (~8 px at 1002 px width).
    margin = max(4, int(round(0.008 * w)))
    return cv2.dilate(keep[lab].astype(np.uint8), disk(margin)) > 0


def remove_annotations(img, ann):
    """Fill the scale bar/text with the surrounding background (Telea inpainting)."""
    if not ann.any():
        return img
    try:
        return cv2.inpaint(img, ann.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA)
    except Exception:  # very old/new OpenCV builds without the photo module
        out = img.copy()
        out[ann] = np.uint8(np.median(img[~ann]))
        return out


def estimate_background(img_f, window):
    """Slowly varying illumination = large median filter (computed on a reduced image for speed).

    The window is several times larger than a particle, so dark particles are ignored and only
    the illumination gradient remains.
    """
    h, w = img_f.shape
    factor = max(1.0, window / 31.0)
    small = cv2.resize(img_f, (max(8, round(w / factor)), max(8, round(h / factor))), interpolation=cv2.INTER_AREA)
    k = int(round(window / factor)) | 1
    k = max(3, min(k, (min(small.shape) - 1) | 1))
    bg = cv2.medianBlur(np.clip(small, 0, 255).astype(np.uint8), k).astype(np.float32)
    bg = cv2.GaussianBlur(bg, (0, 0), k / 6.0)
    return cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)


def mad_sigma(x):
    """Robust standard deviation: 1.4826 * median absolute deviation."""
    return 1.4826 * float(np.median(np.abs(x - np.median(x)))) + 1e-6


def estimate_particle_diameter(contrast, p):
    """Typical particle diameter from a gamma-normalised LoG scale-space (Lindeberg).

    R(x, y, sigma) = -sigma^(2*gamma) * LoG_sigma * contrast. For a disk of radius r the
    response at its centre is maximal at sigma = r / sqrt(4 - 2*gamma). Blob candidates are
    local maxima over (x, y, sigma) that also stand out from the noise of the LoG image at
    their own scale (SNR gate): this rejects the many small peaks produced by the grainy
    carbon background. The response-weighted median sigma of the 300 strongest blobs gives
    the typical size. Computed at half resolution for speed.
    """
    ds = 2
    h, w = contrast.shape
    small = cv2.resize(contrast, (w // ds, h // ds), interpolation=cv2.INTER_AREA)
    sigmas = np.geomspace(p.log_min_sigma / ds, p.log_max_sigma / ds, p.log_num_sigma)
    stack = np.empty((len(sigmas),) + small.shape, np.float32)
    for i, s in enumerate(sigmas):
        g = cv2.GaussianBlur(small, (0, 0), float(s))
        stack[i] = -(s * s) * cv2.Laplacian(g, cv2.CV_32F, ksize=1)
    noise = np.array([mad_sigma(stack[i]) for i in range(len(sigmas))], np.float32)
    snr = stack / noise[:, None, None]
    resp = stack * (sigmas ** (2.0 * p.log_gamma - 2.0)).astype(np.float32)[:, None, None]
    is_max = resp == ndi.maximum_filter(resp, size=(3, 5, 5), mode="nearest")
    is_max[0] = False  # maxima on the first/last scale are not real scale maxima
    is_max[-1] = False
    k_idx, ys, xs = np.nonzero(is_max & (snr > p.log_min_snr))
    if k_idx.size < 3:
        return 30.0
    val = resp[k_idx, ys, xs]
    top = np.argsort(val)[::-1][:300]  # the strongest blobs define the typical size
    sigma_typ = weighted_median(sigmas[k_idx[top]], val[top])
    return float(p.size_factor * sigma_typ * ds)


def hysteresis(img, low, high):
    """Keep connected regions above `low` that contain at least one pixel above `high`."""
    lab, n = ndi.label(img > low)
    if n == 0:
        return np.zeros(img.shape, bool)
    has_seed = np.zeros(n + 1, bool)
    has_seed[np.unique(lab[img > high])] = True
    has_seed[0] = False
    return has_seed[lab]


def labels_touching(labels, region):
    """Labels of objects touching a boolean region (or the image border if region is None)."""
    if region is None:
        edge = np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
    else:
        edge = labels[region]
    return set(np.unique(edge).tolist()) - {0}


def object_features(labels, smooth, area_typ, excluded):
    """Measurements of every candidate object, used to keep single, complete particles.

    area_rel     : area / typical particle area
    solidity     : area / convex-hull area (1 = convex; clusters and irregular blobs are lower)
    eccentricity : 0 = circle, -> 1 = elongated
    mean/max_contrast : contrast inside the object, in background-noise standard deviations
    edge         : mean gradient magnitude on the object boundary (sharp vs. blurred outline)
    """
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    grad = np.sqrt(gx * gx + gy * gy)
    kernel = np.ones((3, 3), np.uint8)
    feats = []
    for rp in regionprops(labels, intensity_image=smooth):
        r0, c0, r1, c1 = rp.bbox
        m = rp.image.astype(np.uint8)
        inner = cv2.erode(np.pad(m, 1), kernel)[1:-1, 1:-1]
        edge_px = grad[r0:r1, c0:c1][(m > 0) & (inner == 0)]
        feats.append(
            {
                "label": rp.label,
                "area": int(rp.area),
                "area_rel": float(rp.area / area_typ),
                "solidity": float(rp.solidity),
                "eccentricity": float(rp.eccentricity),
                "mean_contrast": float(rp.intensity_mean),
                "max_contrast": float(rp.intensity_max),
                "edge": float(edge_px.mean()) if edge_px.size else 0.0,
                "excluded": rp.label in excluded,
            }
        )
    return feats


def is_single_particle(f, p):
    """Decision rule applied to the features of one candidate object."""
    return (
        p.min_area_frac <= f["area_rel"] <= p.max_area_frac
        and f["solidity"] >= p.min_solidity
        and f["eccentricity"] <= p.max_eccentricity
        and f["mean_contrast"] >= p.min_mean_contrast
    )


def split_particles(fg, dist, h):
    """Marker-controlled watershed on the distance map: one marker per h-maximum."""
    markers, _ = ndi.label(h_maxima(dist, max(1.0, h)))
    return watershed(-dist, markers, mask=fg)


def choose_split(fg, lab_a, feats_a, lab_b, feats_b, p):
    """For every connected blob keep the split that explains more of it as single particles.

    lab_a is the coarse split, lab_b the fine one. In each blob, the area covered by objects
    that pass is_single_particle is measured for both splits; the fine split is used only
    when it covers clearly more (10 %), e.g. a cluster of touching particles that the coarse
    split leaves as one irregular object.
    """
    comp, n = ndi.label(fg)
    offset = int(lab_a.max())

    def covered_area(lab, feats):
        ok = np.zeros(int(lab.max()) + 1, bool)
        for f in feats:
            ok[f["label"]] = is_single_particle(f, p)
        return np.bincount(comp[ok[lab] & fg], minlength=n + 1)

    use_b = covered_area(lab_b, feats_b) > 1.1 * covered_area(lab_a, feats_a)
    use_b[0] = False
    in_b = use_b[comp]
    labels = np.where(in_b, np.where(lab_b > 0, lab_b + offset, 0), lab_a)
    comp_a = np.zeros(offset + 1, np.int64)
    comp_a[lab_a[fg]] = comp[fg]
    comp_b = np.zeros(int(lab_b.max()) + 1, np.int64)
    comp_b[lab_b[fg]] = comp[fg]
    feats = [f for f in feats_a if not use_b[comp_a[f["label"]]]]
    feats += [dict(f, label=f["label"] + offset) for f in feats_b if use_b[comp_b[f["label"]]]]
    return labels, feats


def shrink_labels(labels, keep, radius):
    """Erode every kept particle separately (touching particles become separated).

    A pixel survives if its whole disk neighbourhood carries its own label: grey-level
    dilation and erosion of the label image are then equal. Pixels outside the image do
    not erode, so a particle cut by the border still touches the border afterwards.
    """
    lab = np.where(np.isin(labels, keep), labels, 0).astype(np.float32)
    r = int(round(radius))
    if r >= 1:
        k = disk(r)
        lab = np.where(cv2.dilate(lab, k) == cv2.erode(lab, k), lab, 0)
    return lab.astype(np.int32)


def segment_image(img, p=None, debug=False):
    """Segment the full nanoparticles of one grey-level TEM image.

    Returns (mask, info): mask is a bool array (True = particle), info a dict of measurements.
    """
    p = p or Params()
    img = to_gray_u8(img)
    h, w = img.shape
    info = {}

    # 1) Scale bar / text burnt into the image: detect and fill with background.
    ann = find_burnt_in_annotations(img)
    work = remove_annotations(img, ann).astype(np.float32)

    # 2) Flatten the illumination; particles (dark) become positive, then normalise by the noise.
    window = p.bg_window_frac * min(h, w)
    contrast = estimate_background(work, window) - work
    contrast = (contrast - np.median(contrast)) / robust_noise_sigma(contrast)

    # 3) Typical particle diameter measured on this image.
    diameter = estimate_particle_diameter(contrast, p)
    area_typ = np.pi * diameter**2 / 4.0
    info["diameter_px"] = diameter

    # 4) Gaussian smoothing matched to the particle size, re-normalised, hysteresis threshold.
    sigma = max(1.0, p.smooth_frac * diameter)
    smooth = cv2.GaussianBlur(contrast, (0, 0), sigma)
    smooth = (smooth - np.median(smooth)) / robust_noise_sigma(smooth)
    fg = hysteresis(smooth, p.thr_low, p.thr_high) & ~ann

    # 5) Morphological clean-up: fill holes, then opening to remove thin spurs and noise.
    fg = ndi.binary_fill_holes(fg)
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, disk(p.open_frac * diameter)) > 0

    # 6) Split touching particles: watershed on the distance map, one marker per h-maximum.
    #    A coarse split is used by default; blobs it cannot explain as single particles
    #    (typically clusters of touching particles) receive a finer split.
    dist = ndi.distance_transform_edt(fg)
    labels = split_particles(fg, dist, p.split_h_frac * diameter)
    feats = object_features(labels, smooth, area_typ, labels_touching(labels, None))
    if p.split_fine_frac > 0:
        fine = split_particles(fg, dist, p.split_fine_frac * diameter)
        fine_feats = object_features(fine, smooth, area_typ, labels_touching(fine, None))
        labels, feats = choose_split(fg, labels, feats, fine, fine_feats, p)

    # 7) Keep only objects with the size, shape and contrast of one complete particle.
    keep = [f["label"] for f in feats if is_single_particle(f, p)]

    # 8) Tighten the boundaries: erode every kept particle by shrink_frac * diameter.
    final = shrink_labels(labels, keep, p.shrink_frac * diameter)

    # 9) Remove particles cut by the image border or hidden by the scale bar.
    excluded = labels_touching(final, None)
    if ann.any():
        excluded |= labels_touching(final, cv2.dilate(ann.astype(np.uint8), disk(2)) > 0)
    if excluded:
        final[np.isin(final, list(excluded))] = 0
    mask = final > 0
    info["n_particles"] = int(len(np.unique(final)) - 1)
    if debug:
        info.update(annotation=ann, contrast=contrast, smooth=smooth, foreground=fg, labels=labels,
                    objects=feats, final_labels=final)
    return mask, info


# ----------------------------------------------------------------------------------------------
# Metrics (same definitions as the course's evaluation script)
# ----------------------------------------------------------------------------------------------
def calc_dice(mask, gt):
    m, g = mask > 0, gt > 0
    total = int(m.sum()) + int(g.sum())
    return 1.0 if total == 0 else 2.0 * float(np.logical_and(m, g).sum()) / total


def calc_iou(mask, gt):
    m, g = mask > 0, gt > 0
    union = int(np.logical_or(m, g).sum())
    return 1.0 if union == 0 else float(np.logical_and(m, g).sum()) / union


def calc_hausdorff(mask, gt):
    """Symmetric Hausdorff distance between the foreground pixels of the two masks.

    Same value as max(directed_hausdorff(A, B), directed_hausdorff(B, A)) on the pixel
    coordinates (provided script), computed with exact Euclidean distance transforms:
    the distance map of 'not B' gives, at every pixel, the distance to the nearest B pixel.
    """
    m, g = mask > 0, gt > 0
    if not m.any() and not g.any():
        return 0.0
    if not m.any() or not g.any():
        return float("inf")
    to_gt = ndi.distance_transform_edt(~g)
    to_mask = ndi.distance_transform_edt(~m)
    return float(max(to_gt[m].max(), to_mask[g].max()))


# ----------------------------------------------------------------------------------------------
# Visualisation
# ----------------------------------------------------------------------------------------------
# Colour-blind-safe colours (BGR): blue = ground truth, orange = prediction, aqua = match.
BLUE, ORANGE, AQUA = (224, 125, 37), (48, 114, 244), (148, 184, 0)


def draw_contours(img, pred, gt=None, thickness=None):
    """Grey image with predicted contours (orange) and ground-truth contours (blue)."""
    vis = cv2.cvtColor(to_gray_u8(img), cv2.COLOR_GRAY2BGR)
    t = thickness or (1 if max(img.shape) <= 1200 else 2)
    if gt is not None:
        cs, _ = cv2.findContours((gt > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cs, -1, BLUE, t)
    cs, _ = cv2.findContours((pred > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(vis, cs, -1, ORANGE, t)
    return vis


def error_map(img, pred, gt):
    """Colour map: aqua = correct particle pixels, orange = false positive, blue = missed."""
    base = cv2.cvtColor(to_gray_u8(img), cv2.COLOR_GRAY2BGR).astype(np.float32)
    p, g = pred > 0, gt > 0
    colour = np.zeros_like(base)
    colour[p & g] = AQUA
    colour[p & ~g] = ORANGE
    colour[~p & g] = BLUE
    any_ = p | g
    base[any_] = 0.45 * base[any_] + 0.55 * colour[any_]
    return base.astype(np.uint8)


# ----------------------------------------------------------------------------------------------
# Batch processing
# ----------------------------------------------------------------------------------------------
def find_gt(mask_dir, name):
    """Ground-truth file with the same name (or same stem, any image extension)."""
    if not mask_dir:
        return None
    direct = os.path.join(mask_dir, name)
    if os.path.isfile(direct):
        return direct
    stem = os.path.splitext(name)[0]
    for ext in IMAGE_EXTENSIONS:
        cand = os.path.join(mask_dir, stem + ext)
        if os.path.isfile(cand):
            return cand
    return None


def process_folder(image_dir, mask_dir, out_dir, params, limit=None, save_overlays=True, verbose=True, pred_dir=None):
    names = sorted((n for n in os.listdir(image_dir) if n.lower().endswith(IMAGE_EXTENSIONS)), key=natural_key)
    if limit:
        names = names[:limit]
    pred_dir = pred_dir or os.path.join(out_dir, "masks")
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    if save_overlays:
        os.makedirs(os.path.join(out_dir, "overlays"), exist_ok=True)

    rows = []
    t_start = time.time()
    for idx, name in enumerate(names):
        t0 = time.time()
        img = cv2.imread(os.path.join(image_dir, name), cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"  ! cannot read {name}, skipped")
            continue
        img = to_gray_u8(img)
        mask, info = segment_image(img, params)
        mask_u8 = mask.astype(np.uint8) * 255
        stem = os.path.splitext(name)[0]
        cv2.imwrite(os.path.join(pred_dir, stem + ".png"), mask_u8)

        row = {"image": name, "n_particles": info["n_particles"], "diameter_px": round(info["diameter_px"], 1)}
        gt_path = find_gt(mask_dir, name)
        gt = None
        if gt_path:
            gt = to_gray_u8(cv2.imread(gt_path, cv2.IMREAD_UNCHANGED))
            if gt.shape != mask_u8.shape:
                gt = cv2.resize(gt, (mask_u8.shape[1], mask_u8.shape[0]), interpolation=cv2.INTER_NEAREST)
            row.update(dice=calc_dice(mask_u8, gt), iou=calc_iou(mask_u8, gt), hausdorff=calc_hausdorff(mask_u8, gt))
        row["seconds"] = round(time.time() - t0, 2)
        rows.append(row)

        if save_overlays:
            vis = draw_contours(img, mask_u8, gt)
            cv2.imwrite(os.path.join(out_dir, "overlays", stem + ".jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if verbose:
            msg = f"[{idx + 1:3d}/{len(names)}] {name:24s} particles={info['n_particles']:4d}"
            if gt is not None:
                msg += f"  DICE={row['dice']:.4f}  IoU={row['iou']:.4f}  Hausdorff={row['hausdorff']:.2f}"
            print(msg + f"  ({row['seconds']:.1f}s)", flush=True)

    write_report(rows, out_dir, params, time.time() - t_start)
    return rows


def write_report(rows, out_dir, params, seconds):
    if not rows:
        print("No image processed.")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    lines = [f"Images processed: {len(rows)} in {seconds:.1f} s"]
    scored = [r for r in rows if "dice" in r]
    if scored:
        hd = np.array([r["hausdorff"] for r in scored], float)
        finite = hd[np.isfinite(hd)]
        lines += [
            f"Mean DICE      : {np.mean([r['dice'] for r in scored]):.4f}",
            f"Mean IoU       : {np.mean([r['iou'] for r in scored]):.4f}",
            f"Mean Hausdorff : {finite.mean():.2f} px" + ("" if finite.size == hd.size else f" ({hd.size - finite.size} empty masks excluded)"),
            f"Median DICE    : {np.median([r['dice'] for r in scored]):.4f}",
        ]
    lines.append("Parameters: " + ", ".join(f"{k}={v}" for k, v in asdict(params).items()))
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.txt"), "w") as fh:
        fh.write(text + "\n")
    print("\n" + text)


# ----------------------------------------------------------------------------------------------
# Interactive display
# ----------------------------------------------------------------------------------------------
def show_results(image_dir, mask_dir, out_dir, rows, pred_dir=None):
    """One window, three panels per image; arrow keys (or n/p) to browse, q to quit."""
    import matplotlib.pyplot as plt

    if not rows:
        return
    pred_dir = pred_dir or os.path.join(out_dir, "masks")
    state = {"i": 0}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))

    def draw():
        r = rows[state["i"]]
        img = to_gray_u8(cv2.imread(os.path.join(image_dir, r["image"]), cv2.IMREAD_UNCHANGED))
        pred = cv2.imread(os.path.join(pred_dir, os.path.splitext(r["image"])[0] + ".png"), cv2.IMREAD_GRAYSCALE)
        gt_path = find_gt(mask_dir, r["image"])
        gt = to_gray_u8(cv2.imread(gt_path, cv2.IMREAD_UNCHANGED)) if gt_path else None
        for ax in axes:
            ax.clear()
            ax.axis("off")
        axes[0].imshow(img, cmap="gray")
        axes[0].set_title("Input image")
        axes[1].imshow(cv2.cvtColor(draw_contours(img, pred), cv2.COLOR_BGR2RGB))
        axes[1].set_title(f"Segmentation ({r['n_particles']} particles)")
        if gt is not None:
            axes[2].imshow(cv2.cvtColor(error_map(img, pred, gt), cv2.COLOR_BGR2RGB))
            axes[2].set_title("vs ground truth: aqua=match, orange=extra, blue=missed")
        else:
            axes[2].imshow(pred, cmap="gray")
            axes[2].set_title("Binary mask")
        title = f"{r['image']}   [{state['i'] + 1}/{len(rows)}]"
        if "dice" in r:
            title += f"   DICE={r['dice']:.4f}   IoU={r['iou']:.4f}   Hausdorff={r['hausdorff']:.2f} px"
        fig.suptitle(title + "      (arrows / n,p: browse   q: quit)")
        fig.tight_layout()
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key in ("right", "n", " "):
            state["i"] = (state["i"] + 1) % len(rows)
        elif event.key in ("left", "p"):
            state["i"] = (state["i"] - 1) % len(rows)
        elif event.key == "q":
            plt.close(fig)
            return
        else:
            return
        draw()

    fig.canvas.mpl_connect("key_press_event", on_key)
    draw()
    plt.show()


# ----------------------------------------------------------------------------------------------
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Classical segmentation of nanoparticles in TEM images.")
    ap.add_argument("--images", default=os.path.join(here, "images"), help="folder with the TEM images")
    ap.add_argument("--masks", default=os.path.join(here, "masks"), help="folder with the ground-truth masks (optional)")
    ap.add_argument("--out", default=os.path.join(here, "results"), help="output folder")
    ap.add_argument("--pred-dir", default=None,
                    help="folder for the predicted masks (default: <out>/masks); e.g. Masks/TEM39 for an external evaluation script")
    ap.add_argument("--limit", type=int, default=None, help="process only the first N images")
    ap.add_argument("--no-show", action="store_true", help="do not open the result viewer")
    ap.add_argument("--no-overlays", action="store_true", help="do not save the contour overlays")
    ap.add_argument("--threads", type=int, default=int(_THREADS), help="max CPU threads (default 4)")
    args = ap.parse_args()

    cv2.setNumThreads(max(1, args.threads))
    limit_cpu_priority()
    if args.no_show:
        import matplotlib

        matplotlib.use("Agg")
    mask_dir = args.masks if args.masks and os.path.isdir(args.masks) else None
    if mask_dir is None:
        print("No ground-truth folder found: metrics are skipped.")

    params = Params()
    rows = process_folder(args.images, mask_dir, args.out, params, args.limit, save_overlays=not args.no_overlays,
                          pred_dir=args.pred_dir)
    if not args.no_show:
        show_results(args.images, mask_dir, args.out, rows, pred_dir=args.pred_dir)


if __name__ == "__main__":
    main()
