"""Scoring rules for the RIDER study. The rules themselves are in PROTOCOL.md."""

import numpy as np
from scipy.stats import binomtest

# Every limit here comes from PROTOCOL.md
SIZE_TOLERANCE = 0.20
TUMOURS = 28
MIN_MEASURED = 20
MAX_FALSE_POSITIVE_RATE = 0.10
MIN_SIZE_AGREEMENT = 0.80


def _require_measured(*values):
    """A refused scan has no number. Stop here, so it is never scored as a result."""
    for value in values:
        if value is None or not np.isfinite(value):
            raise ValueError("Missing measurement: count this tumour as refused")


def reference_long_axis_mm(contours):
    """
    Calculate the longest axis across independent contours.

    Parameters
    ----------
    contours : iterable of array-like
        Each contour contains (x, y) points in millimetres.
        Contours are evaluated independently and never joined.

    Returns
    -------
    float
        Maximum Euclidean distance within any single contour.
    """

    longest = 0.0
    found = False
    for contour in contours:
        points = np.asarray(contour, dtype=float)

        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("Each contour must have shape (N, 2)")

        if not np.all(np.isfinite(points)):
            raise ValueError("Contour points must be finite")

        if len(points) == 0:
            continue

        found = True

        # distance between every pair of points, within this contour only
        differences = points[:, np.newaxis, :] - points[np.newaxis, :, :]
        distances = np.linalg.norm(differences, axis=2)

        longest = max(longest, float(np.max(distances)))

    if not found:
        raise ValueError("At least one non-empty contour is required")

    return longest


def is_false_positive(value_a, uncertainty_a, value_b, uncertainty_b):
    """
    Determine whether argus would report a change between two measurements.

    True when they differ by more than both uncertainties added together.
    This is the same rule as within() in desktop/src/timeline.rs.
    """

    _require_measured(value_a, uncertainty_a, value_b, uncertainty_b)

    if uncertainty_a < 0 or uncertainty_b < 0:
        raise ValueError("Uncertainty must be non-negative")

    return abs(value_a - value_b) > uncertainty_a + uncertainty_b


def is_size_right(argus_a_mm, reference_a_mm, argus_b_mm, reference_b_mm, tolerance=SIZE_TOLERANCE):
    """
    Determine whether argus's size is right on both scans.

    Each scan is compared with the outline drawn on that same scan.
    """

    _require_measured(argus_a_mm, reference_a_mm, argus_b_mm, reference_b_mm)

    if reference_a_mm <= 0 or reference_b_mm <= 0:
        raise ValueError("Reference size must be positive")

    if tolerance < 0:
        raise ValueError("Tolerance must be non-negative")

    return (
        abs(argus_a_mm - reference_a_mm) <= tolerance * reference_a_mm
        and abs(argus_b_mm - reference_b_mm) <= tolerance * reference_b_mm
    )


def rate_with_95_ci(successes, total):
    """
    Calculate an observed percentage rate and its exact
    95% Clopper-Pearson confidence interval.

    Returns
    -------
    tuple
        (rate, lower_bound, upper_bound), all percentages.
    """

    if total <= 0:
        raise ValueError("Total must be positive")

    if not isinstance(successes, (int, np.integer)):
        raise ValueError("Successes must be an integer")

    if not isinstance(total, (int, np.integer)):
        raise ValueError("Total must be an integer")

    if not 0 <= successes <= total:
        raise ValueError("Successes must be between zero and total")

    result = binomtest(successes, total)

    interval = result.proportion_ci(
        confidence_level=0.95,
        method="exact",
    )

    rate = successes / total * 100
    lower = interval.low * 100
    upper = interval.high * 100

    return rate, lower, upper


def verdict_from_all_tumors(*, false_positives, sizes_right):
    """
    Evaluate all 28 tumours.

    Parameters
    ----------
    false_positives : iterable of bool or None
        What is_false_positive() returned for each tumour.
    sizes_right : iterable of bool or None
        What is_size_right() returned for each tumour, in the same order.

    A tumour argus refused is None in both lists. It is never left out.

    Returns
    -------
    str
        "pass", "fail", or "no answer".
    """

    false_positives = list(false_positives)
    sizes_right = list(sizes_right)

    if len(false_positives) != TUMOURS or len(sizes_right) != TUMOURS:
        raise ValueError(f"Expected {TUMOURS} tumours in each list, with None for a refused one")

    for value in false_positives + sizes_right:
        if value is not None and not isinstance(value, (bool, np.bool_)):
            raise ValueError("Each tumour must be True, False or None")

    for false_positive, size_right in zip(false_positives, sizes_right):
        if (false_positive is None) != (size_right is None):
            raise ValueError("A refused tumour must be None in both lists")

    measured = sum(value is not None for value in false_positives)

    if measured < MIN_MEASURED:
        return "no answer"

    false_positive_rate = sum(value for value in false_positives if value is not None) / measured
    size_agreement = sum(value for value in sizes_right if value is not None) / measured

    if false_positive_rate > MAX_FALSE_POSITIVE_RATE:
        return "fail"

    if size_agreement < MIN_SIZE_AGREEMENT:
        return "fail"

    return "pass"
