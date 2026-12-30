"""Measures every labelled pore."""
import numpy as np
import pandas as pd
from skimage import measure

COLUMNS = ["pore_id", "area", "perimeter", "circularity",
           "aspect_ratio", "eccentricity", "touches_edge"]


def measure_pores(labels):
    height, width = labels.shape
    rows = []
    for pore in measure.regionprops(labels):
        top, left, bottom, right = pore.bbox
        p = pore.perimeter
        major, minor = pore.axis_major_length, pore.axis_minor_length
        rows.append({
            "pore_id": pore.label,
            "area": float(pore.area),
            "perimeter": p,
            # 4*pi*A/P^2; capped because pixel edges can push it above 1
            "circularity": min(4 * np.pi * pore.area / p**2, 1.0) if p else np.nan,
            "aspect_ratio": major / minor if minor else np.nan,
            "eccentricity": pore.eccentricity,
            "touches_edge": top == 0 or left == 0 or bottom == height or right == width,
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def porosity(mask):
    """Percentage of image pixels that are pore."""
    return 100 * np.count_nonzero(mask) / mask.size
