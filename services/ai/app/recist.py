"""Lesion diameters the way RECIST reports them.

Both are measured on one axial slice: the long axis is the longest line
across the lesion, the short axis the widest extent at right angles to it.
The slice is the one where the long axis is greatest.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def _edge(mask_2d: np.ndarray) -> np.ndarray:
    """Outline pixels as (row, col): the longest line always ends on the outline."""
    return np.argwhere(mask_2d & ~ndimage.binary_erosion(mask_2d))


# about 7 mm across at 1.5 mm pixels: wider than a vessel tail, narrower than
# a lesion worth measuring
DISC = np.hypot(*np.mgrid[-2:3, -2:3]) <= 2.3


def _largest(mask_2d: np.ndarray) -> np.ndarray:
    """The biggest connected piece: strays elsewhere don't count."""
    labels, count = ndimage.label(mask_2d)
    if count < 2:
        return mask_2d
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


def axial_axes(mask: np.ndarray, spacing_zyx) -> dict:
    """Long and short axis in mm for a [z, y, x] mask, and where they are.

    Thin tails (a vessel the lesion leaked into) are trimmed before the long
    axis is taken, since one is enough to stretch it. The short axis uses the
    untrimmed outline, which trimming would make too narrow.

    Distances run between pixel centres, so one pixel is added to reach the
    lesion's outer edges; without it a 20 mm sphere reads about 19.
    """
    sy, sx = float(spacing_zyx[1]), float(spacing_zyx[2])
    pixel = (sy + sx) / 2.0
    best = {"long_mm": 0.0, "short_mm": 0.0, "slice": None, "long_ends_zyx": None}

    trimmed = np.zeros(mask.shape, bool)
    for z in np.flatnonzero(mask.any(axis=(1, 2))):
        trimmed[z] = ndimage.binary_opening(mask[z], DISC)
    if not trimmed.any():
        trimmed = mask.astype(bool)  # smaller than the disc everywhere

    for z in np.flatnonzero(trimmed.any(axis=(1, 2))):
        piece = _largest(trimmed[z])
        points = _edge(piece) * (sy, sx)
        if len(points) < 2:
            continue

        gaps = points[:, None, :] - points[None, :, :]
        distance = np.sqrt((gaps**2).sum(-1))
        i, j = np.unravel_index(np.argmax(distance), distance.shape)
        if distance[i, j] + pixel <= best["long_mm"]:
            continue

        # short axis: how far the untrimmed outline spreads across the long axis
        labels, _ = ndimage.label(mask[z])
        whole = _edge(labels == labels[piece].max()) * (sy, sx)
        along = (points[j] - points[i]) / distance[i, j]
        across = whole @ np.array([-along[1], along[0]])

        long_mm = float(distance[i, j] + pixel)
        best = {
            "long_mm": long_mm,
            # a side tail can't make the short axis the longer one
            "short_mm": min(float(across.max() - across.min() + pixel), long_mm),
            "slice": int(z),
            "long_ends_zyx": [
                [int(z), *(points[i] / (sy, sx)).round().astype(int).tolist()],
                [int(z), *(points[j] / (sy, sx)).round().astype(int).tolist()],
            ],
        }

    return best
