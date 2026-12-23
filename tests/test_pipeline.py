"""End-to-end checks of segment_image and of the command-line interface on synthetic images."""

import csv
import os
import subprocess
import sys

import cv2
import numpy as np

import segment_nanoparticles as sn
from conftest import CENTRES, ROOT


def test_finds_every_complete_particle(synthetic):
    img, gt = synthetic
    mask, info = sn.segment_image(img)
    assert mask.shape == img.shape and mask.dtype == bool
    assert info["n_particles"] == len(CENTRES)
    # Every ground-truth particle is covered (one connected component each).
    n_labels, labels = cv2.connectedComponents(mask.astype(np.uint8))
    assert n_labels - 1 == len(CENTRES)
    for cy, cx in CENTRES:
        assert mask[cy, cx]
    assert sn.calc_dice(mask, gt) > 0.6


def test_particles_cut_by_the_border_are_ignored(synthetic):
    img, _ = synthetic
    mask, _ = sn.segment_image(img)
    assert not mask[0, :].any() and not mask[-1, :].any()
    assert not mask[:, 0].any() and not mask[:, -1].any()
    assert not mask[150, 5] and not mask[img.shape[0] - 4, 300]


def test_colour_input_is_accepted(synthetic):
    img, _ = synthetic
    grey_mask, _ = sn.segment_image(img)
    colour_mask, _ = sn.segment_image(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    assert np.array_equal(grey_mask, colour_mask)


def test_command_line_batch_run(synthetic_folder):
    out = synthetic_folder / "results"
    cmd = [sys.executable, os.path.join(ROOT, "segment_nanoparticles.py"),
           "--images", str(synthetic_folder / "images"), "--masks", str(synthetic_folder / "masks"),
           "--out", str(out), "--no-show", "--threads", "2"]
    env = dict(os.environ, MPLBACKEND="Agg")
    subprocess.run(cmd, check=True, env=env, capture_output=True, text=True, timeout=300)

    names = sorted(os.listdir(synthetic_folder / "images"))
    assert sorted(os.listdir(out / "masks")) == names
    assert sorted(os.listdir(out / "overlays")) == [n.replace(".png", ".jpg") for n in names]
    pred = cv2.imread(str(out / "masks" / names[0]), cv2.IMREAD_GRAYSCALE)
    assert set(np.unique(pred)) <= {0, 255}

    with open(out / "metrics.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["image"] for r in rows] == names
    assert all(float(r["dice"]) > 0.6 for r in rows)
