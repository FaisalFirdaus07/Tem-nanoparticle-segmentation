"""Shared fixtures: synthetic TEM-like images, so the tests need no course data."""

import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Seven complete particles, well inside the image.
CENTRES = [(80, 90), (80, 200), (90, 330), (200, 120), (210, 260), (220, 390), (160, 200)]
RADIUS = 14


def make_tem_like(seed=0, h=320, w=480, r=RADIUS):
    """Dark disks on a bright, unevenly lit, noisy background, plus two disks cut by the border.

    Returns (image, ground_truth): the ground truth holds only the complete particles, as in
    the course annotations.
    """
    rng = np.random.default_rng(seed)
    gt = np.zeros((h, w), np.uint8)
    for cy, cx in CENTRES:
        cv2.circle(gt, (cx, cy), r, 255, -1)
    clipped = np.zeros_like(gt)
    cv2.circle(clipped, (5, 150), r, 255, -1)  # cut by the left border
    cv2.circle(clipped, (300, h - 4), r, 255, -1)  # cut by the bottom border
    img = np.full((h, w), 170.0) + np.linspace(-15, 15, w)[None, :]  # illumination gradient
    img[(gt | clipped) > 0] = 95
    img = cv2.GaussianBlur(img, (0, 0), 1.2) + rng.normal(0, 6, (h, w))
    return np.clip(img, 0, 255).astype(np.uint8), gt


@pytest.fixture
def synthetic():
    return make_tem_like()


@pytest.fixture
def synthetic_folder(tmp_path):
    """images/ and masks/ folders with three synthetic images, laid out like the course dataset."""
    img_dir, mask_dir = tmp_path / "images", tmp_path / "masks"
    img_dir.mkdir()
    mask_dir.mkdir()
    for seed in range(3):
        img, gt = make_tem_like(seed)
        cv2.imwrite(str(img_dir / f"TEM_SYN_{seed}.png"), img)
        cv2.imwrite(str(mask_dir / f"TEM_SYN_{seed}.png"), gt)
    return tmp_path
