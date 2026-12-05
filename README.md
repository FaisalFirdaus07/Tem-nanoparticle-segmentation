# Nanoparticle segmentation in TEM images

`segment_nanoparticles.py` finds every complete nanoparticle in greyscale transmission electron
microscopy (TEM) images with classical image processing only: no machine learning and no deep
learning. It processes a folder of images one at a time, shows the result and scores it against
ground-truth masks with DICE, IoU and Hausdorff distance.

Group project for an M2 image-processing course, November 2026. The course dataset is not included.

## Results

Scores on the 136 images of the course dataset:

| Metric | Mean | Median |
|---|---|---|
| DICE | 0.658 | 0.685 |
| IoU | 0.521 | 0.521 |
| Hausdorff distance (px) | 187.6 | 157.4 |

The metric functions follow the definitions of the course's evaluation script and give the same
values on this dataset.

## Quick start

```
pip install -r requirements.txt
python segment_nanoparticles.py
```

By default the script reads `images/` and `masks/` next to it, writes its output to `results/` and
then opens a viewer. In the viewer, the right arrow or `n` shows the next image, the left arrow or
`p` the previous one, and `q` quits.

Two other common runs:

```
python segment_nanoparticles.py --no-show --out results_final
python segment_nanoparticles.py --images path/to/TEM39 --masks path/to/gt/TEM39 --out results_TEM39
```

## Input and output

- Images: `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff` or `.bmp`. Colour images are converted to grey levels.
- Ground truth: one mask per image, with the same file name or the same name and another image
  extension. Without a mask folder the script still segments the images but skips the metrics.
- Output folder:
  - `masks/<image name>.png`: binary masks (0 and 255)
  - `overlays/<image name>.jpg`: contours on the image, prediction in orange, ground truth in blue
  - `metrics.csv`: per image, the number of particles, the measured diameter, DICE, IoU,
    Hausdorff distance and run time

## Options

| Option | Default | Effect |
|---|---|---|
| `--images DIR` | `images/` | Folder with the TEM images |
| `--masks DIR` | `masks/` | Ground-truth masks (optional) |
| `--out DIR` | `results/` | Output folder |
| `--pred-dir DIR` | `<out>/masks` | Folder for the predicted masks |
| `--limit N` | all images | Process only the first N images |
| `--no-show` | off | Batch mode, no viewer |
| `--no-overlays` | off | Do not save the overlays |
| `--threads N` | 4 | Maximum CPU threads |

`--pred-dir` helps with an external evaluation script that expects the predicted masks and the
ground truth in matching sub-folders, for example:

```
python segment_nanoparticles.py --images TEST/TEM39 --masks GT/TEM39 --out results_TEM39 --pred-dir Masks/TEM39
```

## Method

`D` is the particle diameter measured on each image. Every geometric parameter is relative to `D`
and every threshold is in units of the measured background noise, so the same settings work for
small and large particles.

1. Scale bar and label: found as a long, flat line of extreme grey level plus same-level text next
   to it, then inpainted.
2. Illumination flattening: a large median background is subtracted and the result is divided by
   the robust noise standard deviation.
3. Particle size `D`: gamma-normalised Laplacian-of-Gaussian scale-space with an SNR gate.
4. Detection: Gaussian smoothing (sigma = 0.1 D) and hysteresis thresholding (2.5 / 1.5 noise std).
5. Clean-up: hole filling and opening (radius 0.06 D).
6. Touching particles: watershed on the distance map with h-maxima markers (h = 0.3 D).
7. Single-particle rule: 0.3 to 20 times the typical area, solidity >= 0.8, eccentricity <= 0.9,
   mean contrast >= 2 noise std.
8. Boundary tightening: each particle is eroded by 0.06 D.
9. Clipped particles: anything touching the image border or the scale bar is removed.
10. Scoring: DICE, IoU and Hausdorff distance.

## Developer scripts

The scripts in `dev/` were used to design and tune the pipeline. They read `images/` and `masks/`,
and any file they write goes to `dev/out/`.

| Script | Purpose |
|---|---|
| `analyze_dataset.py` | Dataset statistics used for the design |
| `check_overlay_text.py` | Check of the scale-bar and text detector |
| `dev_eval.py` | Evaluation on a subset, with diagnostics and overlays |
| `object_analysis.py` | Features of every candidate object, recall and oracle DICE |
| `filter_explore.py` | Offline search of the object-filter thresholds |
| `param_sweep.py` | One-at-a-time sweep of the detection parameters |
| `refine_experiment.py` | Boundary-refinement variants |
| `scale_experiment.py` | Particle-size estimators against the ground truth |

Example:

```
python dev/dev_eval.py --subset all --tag v2 --set thr_low=1.2 --set smooth_frac=0.12
```

## Run time

Images are processed one at a time with at most four CPU threads (`--threads N` changes this), and
the process lowers its own priority, so the computer stays usable during a run. A full run over the
136 images takes about 1.5 minutes: 0.45 s for a 1002 x 668 image and 1.95 s for a 2004 x 1335 image.

## Requirements

Python 3 with NumPy, OpenCV, SciPy, scikit-image and Matplotlib; psutil is optional.
`requirements.txt` gives the minimum versions and the versions the code was tested with.
