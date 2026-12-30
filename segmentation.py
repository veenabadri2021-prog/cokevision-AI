"""Separates dark pores from the brighter coke matrix."""
import cv2
import numpy as np
from skimage import measure


def segment_pores(smooth, kernel_size=3, min_area=30):
    """Return (Otsu mask, cleaned mask, labelled pores)."""
    # Otsu picks the threshold itself. INV makes dark pixels (pores) white.
    threshold, binary = cv2.threshold(
        smooth, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if smooth.min() == smooth.max():      # blank image: nothing to separate
        binary[:] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)    # drop specks
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)   # fill gaps

    # Give each connected white region an ID, then erase the tiny ones.
    labels = measure.label(closed > 0, connectivity=2)
    areas = np.bincount(labels.ravel())
    keep = areas >= min_area
    keep[0] = False                       # ID 0 is the background
    clean = keep[labels]
    return binary, (clean * 255).astype(np.uint8), measure.label(clean, connectivity=2)


def draw_outlines(gray, mask):
    """Original image with teal pore boundaries."""
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(overlay, contours, -1, (20, 230, 200), 1)
    return overlay
