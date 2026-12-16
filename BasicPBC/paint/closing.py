"""Morphological gap closing for segmentation, without changing the model input."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt


def closing_bridges(line, size=3):
    """Return the added ink pixels of a square closing on RGBA stroke alpha."""
    if size < 1 or size % 2 == 0:
        raise ValueError("Closing size must be a positive odd integer")
    # Match LineArt's fill threshold (alpha < 127).
    ink = (line[:, :, 3] >= 127).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel, borderType=cv2.BORDER_REPLICATE)
    return (closed != 0) & (ink == 0)


def assign_bridge_labels(labels, bridges):
    """Replace synthetic barriers in place with their nearest nonzero fill labels."""
    if bridges.any() and labels.any():
        nearest = distance_transform_edt(labels == 0, return_distances=False, return_indices=True)
        labels[bridges] = labels[tuple(nearest[:, bridges])]
