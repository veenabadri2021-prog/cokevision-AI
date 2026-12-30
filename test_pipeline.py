"""Checks the measurements on a drawn image whose true values are known."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import measure_pores, porosity
from src.preprocessing import denoise
from src.segmentation import segment_pores

image = np.full((400, 400), 180, np.uint8)
cv2.circle(image, (100, 100), 40, 30, -1)                  # circle, radius 40
cv2.ellipse(image, (270, 270), (60, 30), 0, 0, 360, 30, -1)  # 2:1 ellipse

_, mask, labels = segment_pores(denoise(image))
pores = measure_pores(labels)
expected = 100 * np.pi * (40**2 + 60 * 30) / image.size

assert len(pores) == 2
assert abs(porosity(mask) - expected) < 0.5
assert pores.circularity.iloc[0] > 0.85
assert abs(pores.aspect_ratio.iloc[0] - 1) < 0.05
assert abs(pores.aspect_ratio.iloc[1] - 2) < 0.1
assert not segment_pores(np.full((50, 50), 128, np.uint8))[1].any()

print(pores.round(3).to_string(index=False))
print(f"Porosity {porosity(mask):.2f}% (expected about {expected:.2f}%)")
print("ALL TESTS PASSED")
