# Nanoparticle segmentation in TEM images

[![CI](https://github.com/FaisalFirdaus07/Tem-nanoparticle-segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/FaisalFirdaus07/Tem-nanoparticle-segmentation/actions/workflows/ci.yml)

> **Group project.** This was built by a team of four students for the image-processing course
> of a Master 2 (M2) programme, in November 2026. The course dataset belongs to the course and is
> not included here.

`segment_nanoparticles.py` segments every complete nanoparticle in greyscale transmission electron
microscopy (TEM) images. It uses classical image processing only, with no machine learning and no
deep learning. Images are processed one at a time; the script shows each result and scores it
against the ground-truth masks with DICE, IoU and the Hausdorff distance.

## Results

On the 136 annotated images of the course dataset:

| Metric | Mean | Median | Best |
|---|---|---|---|
| DICE | 0.658 | 0.685 | 0.937 |
| IoU | 0.521 | 0.521 | 0.881 |
| Hausdorff distance (px) | 187.6 | 157.4 | 12.1 |

Best is the best single-image score for each metric (highest DICE and IoU, lowest Hausdorff
distance), so the values do not all come from the same image.

The metric functions use the same definitions as the evaluation script supplied with the course,
and both give identical values on this dataset.

The outputs of that final run are in [`results_final/`](results_final):
[`metrics.csv`](results_final/metrics.csv) (scores for each image),
[`summary.txt`](results_final/summary.txt) (means and the parameters used) and the 136 predicted
masks in `results_final/masks/`. The full-size overlays are not included because they contain the
course images; three examples are:

| Best (DICE 0.937) | Median (DICE 0.690) | Worst (DICE 0.000) |
|---|---|---|
| ![TEM_RAW_069_1](results_final/examples/TEM_RAW_069_1.jpg) | ![TEM_RAW_036_4](results_final/examples/TEM_RAW_036_4.jpg) | ![TEM_RAW_086_4](results_final/examples/TEM_RAW_086_4.jpg) |

Orange is the prediction and blue the ground truth. More figures from the report:

- [Pipeline steps on one image](docs/figures/fig04_pipeline.png)
- [DICE across development versions](docs/figures/fig07_history.png)
- [Distribution of the scores](docs/figures/fig08_distributions.png)
- [Scores for each source image](docs/figures/fig09_per_source.png)
- [Typical results](docs/figures/fig11_examples.png) and [failure cases](docs/figures/fig12_failures.png)

## Quick start

```
pip install -r requirements.txt
python segment_nanoparticles.py
```

With no arguments, the script reads `images/` and `masks/` from its own folder, writes everything
to `results/` and opens a viewer. Use the right arrow or `n` for the next image, the left arrow or
`p` for the previous one, and `q` to quit.

Two other typical runs:

```
python segment_nanoparticles.py --no-show --out results_final
python segment_nanoparticles.py --images path/to/TEM39 --masks path/to/gt/TEM39 --out results_TEM39
```

## Data layout

The dataset is not part of this repository. To run the script on your own data, put the images
and their masks next to it, with matching file names:

```
images/   TEM_RAW_010_1.png, TEM_RAW_010_2.png, ...
masks/    TEM_RAW_010_1.png, TEM_RAW_010_2.png, ...   (white = particle, black = background)
```

- Accepted image formats: `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`. Colour images are
  converted to grey levels.
- A mask may have the same name as its image or the same stem with another image extension.
  Without a mask folder the images are still segmented, but no metrics are computed.

The output folder contains:

- `masks/<image name>.png`: binary masks (0 and 255)
- `overlays/<image name>.jpg`: contours drawn on the image, prediction in orange and ground truth in blue
- `metrics.csv`: for each image, the number of particles, the measured diameter, DICE, IoU,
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
| `--no-overlays` | off | Skip the overlays |
| `--threads N` | 4 | Maximum number of CPU threads |

`--pred-dir` is useful when an external evaluation script expects predictions and ground truth in
matching sub-folders, for example:

```
python segment_nanoparticles.py --images TEST/TEM39 --masks GT/TEM39 --out results_TEM39 --pred-dir Masks/TEM39
```

## Method

![Segmentation pipeline: input image, ten processing steps in six stages, output mask](docs/pipeline.jpg)

Below, `D` is the particle diameter measured on each image. Geometric parameters are given
relative to `D`, and thresholds are given in units of the measured background noise, so one set
of settings covers both small and large particles.

1. Scale bar and label: detected as a long, flat line at an extreme grey level with text of the
   same level beside it, then inpainted.
2. Illumination flattening: a large median-filtered background is subtracted and the result is
   divided by a robust estimate of the noise standard deviation.
3. Particle size `D`: gamma-normalised Laplacian-of-Gaussian scale space with an SNR gate.
4. Detection: Gaussian smoothing (sigma = 0.1 D), then hysteresis thresholding at 2.5 / 1.5 noise std.
5. Clean-up: hole filling and a morphological opening of radius 0.06 D.
6. Touching particles: watershed on the distance map, with h-maxima markers (h = 0.3 D).
7. Single-particle rule: area between 0.3 and 20 times the typical area, solidity >= 0.8,
   eccentricity <= 0.9 and mean contrast >= 2 noise std.
8. Boundary tightening: each particle is eroded by 0.06 D.
9. Clipped particles: anything touching the image border or the scale bar is dropped.
10. Scoring: DICE, IoU and Hausdorff distance.

## Repository structure

```
Tem-nanoparticle-segmentation/
├── segment_nanoparticles.py     segmentation, metrics, saving and the result viewer
├── requirements.txt             runtime dependencies (minimum and tested versions)
├── requirements-dev.txt         runtime dependencies plus pytest and ruff
├── pyproject.toml               pytest and ruff settings
├── dev/                         scripts used to design and tune the pipeline
│   ├── analyze_dataset.py
│   ├── check_overlay_text.py
│   ├── dev_eval.py
│   ├── filter_explore.py
│   ├── object_analysis.py
│   ├── param_sweep.py
│   ├── refine_experiment.py
│   └── scale_experiment.py
├── tests/                       tests on synthetic images (no course data needed)
│   ├── conftest.py
│   ├── test_metrics.py
│   └── test_pipeline.py
├── results_final/               output of the final run on the 136 course images
│   ├── metrics.csv              DICE, IoU and Hausdorff distance for each image
│   ├── summary.txt              means, medians and the parameters used
│   ├── masks/                   the 136 predicted masks
│   └── examples/                best, median and worst overlays
├── docs/
│   ├── pipeline.jpg             diagram of the ten pipeline steps
│   ├── Nanoparticle_Segmentation_Presentation.pptx
│   │                            project slides (15 + 2 backup, with speaker notes)
│   └── figures/                 figures from the project report
└── .github/workflows/ci.yml     lint and tests on every push
```

The course dataset (`images/`, `masks/`) is not part of the repository; see "Data layout" above.

## Developer scripts

The scripts in `dev/` were used while designing and tuning the pipeline. They read `images/` and
`masks/` and write anything they produce to `dev/out/`.

| Script | Purpose |
|---|---|
| `analyze_dataset.py` | Dataset statistics that guided the design |
| `check_overlay_text.py` | Check of the scale-bar and text detector |
| `dev_eval.py` | Evaluation on a subset, with diagnostics and overlays |
| `object_analysis.py` | Features of every candidate object, recall and oracle DICE |
| `filter_explore.py` | Offline search for the object-filter thresholds |
| `param_sweep.py` | One-at-a-time sweep of the detection parameters |
| `refine_experiment.py` | Boundary-refinement variants |
| `scale_experiment.py` | Particle-size estimators compared with the ground truth |

Example:

```
python dev/dev_eval.py --subset all --tag v2 --set thr_low=1.2 --set smooth_frac=0.12
```

## Tests

The tests build synthetic TEM-like images (dark disks on an unevenly lit, noisy background, two
of them cut by the image border), so they run without the course data:

```
pip install -r requirements-dev.txt
pytest
ruff check .
```

They check the metric functions against hand-computed values and SciPy's Hausdorff distance,
confirm that every complete particle is found and that clipped ones are dropped, and run the
command-line interface end to end. GitHub Actions runs the same checks on Python 3.10 and 3.12.

## Limitations

- Every threshold is relative to the background noise, so the pipeline assumes particles are
  present. On an image containing only noise it still returns small spurious objects.
- Settings were tuned on the 136 course images; other microscopes or particle shapes may need
  new values in the `Params` dataclass.

## Run time

Images are processed one at a time with at most four CPU threads (change this with `--threads N`),
and the process lowers its own priority so the computer stays usable during a run. All 136 images
take about 1.5 minutes: 0.45 s for a 1002 x 668 image and 1.95 s for a 2004 x 1335 image.

## Requirements

Python 3.10 or newer, with NumPy, OpenCV, SciPy, scikit-image and Matplotlib; psutil is optional.
`requirements.txt` lists the minimum versions and the versions the code was tested with.
