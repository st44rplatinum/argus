"""measure a lesion inside an outline drawn by hand, on one slice"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .recist import _edge


def fill(points, shape):
    """which px are inside, as (rows, cols) array of T/F"""

    points = np.asarray(points, dtype=float)

    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        return np.zeros(shape, dtype=bool)

    pr, pc = points.T
    rows, cols = np.indices(shape, dtype=float)
    inside = np.zeros(shape, dtype=bool)

    # raycasting, px coords are evaluated at px centres
    j = len(points) - 1

    for i in range(len(points)):
        crossing = (
            (pr[i] > rows) != (pr[j] > rows)
        ) & (
            cols < (pc[j] - pc[i]) *
            (rows - pr[i]) / (pr[j] - pr[i] + 1e-12) + pc[i]
        )

        inside ^= crossing
        j = i

    return inside


def mean_hu(hu, mask, spacing):
    """avg hu inside, without the blurred outer 2 mm."""
    hu = np.asarray(hu, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    spacing = tuple(map(float, spacing))

    if hu.shape != mask.shape:
        raise ValueError("HU and mask must have the same shape")

    if len(spacing) != 2 or any(s <= 0 for s in spacing):
        raise ValueError("Spacing must contain positive row and column values")

    if not mask.any():
        return float("NaN")

    # distance from each interior px to the exterior in mm
    distance = ndimage.distance_transform_edt(mask, sampling=spacing)

    # discard the outer 2 mm, or the outer half of a lesion too small to have a core.
    # argus's own average does the same, so the two can be compared
    core = mask & (distance > min(2.0, distance.max() / 2))

    values = hu[core]
    values = values[np.isfinite(values)]

    return float(np.mean(values)) if values.size else float("nan")


def measure(points, hu, spacing):
    """Everything the panel shows. hu is one slice, spacing is (row, column) in mm."""
    hu = np.asarray(hu, dtype=float)
    sy, sx = map(float, spacing)

    if hu.ndim != 2:
        raise ValueError("hu must be a 2D axial slice")

    if sy <= 0 or sx <= 0:
        raise ValueError("spacing must be positive")

    mask = fill(points, hu.shape)

    if not mask.any():
        raise ValueError("nothing is inside the outline")

    # Ignore disconnected stray regions.
    labels, count = ndimage.label(mask)
    if count:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = labels == sizes.argmax()

    edge = _edge(mask)

    if len(edge) < 2:
        long_mm = short_mm = 0.0
        ends = []
    else:
        # Physical coordinates.
        physical = edge * (sy, sx)

        gaps = physical[:, None, :] - physical[None, :, :]
        distances = np.sqrt((gaps ** 2).sum(axis=-1))

        i, j = np.unravel_index(
            np.argmax(distances),
            distances.shape,
        )

        pixel = (sy + sx) / 2.0
        long_mm = float(distances[i, j] + pixel)

        # Short axis perpendicular to the long axis.
        direction = (
            physical[j] - physical[i]
        ) / max(distances[i, j], 1e-12)

        perpendicular = np.array([-direction[1], direction[0]])

        across = physical @ perpendicular
        short_mm = min(
            float(across.max() - across.min() + pixel),
            long_mm,
        )

        ends = [
            edge[i].astype(int).tolist(),
            edge[j].astype(int).tolist(),
        ]

    area_mm2 = float(mask.sum() * sy * sx)

    return {
        "long_axis_mm": long_mm,
        "short_axis_mm": short_mm,
        "area_mm2": area_mm2,
        "mean_hu": mean_hu(hu, mask, spacing),
        "edge": edge.tolist(),
        "long_axis": ends,
    }
