"""Turns an uploaded file into a clean grayscale image."""
import cv2
import numpy as np


def load_gray(file_bytes):
    """Decode image bytes; colour is dropped because pores differ by brightness."""
    gray = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("This file could not be read as an image.")
    return gray


def denoise(gray, median_size=3, gaussian_size=5):
    """Median removes speckle dots; Gaussian smooths grain. Sizes must be odd."""
    median = cv2.medianBlur(gray, median_size)
    return cv2.GaussianBlur(median, (gaussian_size, gaussian_size), 0)
