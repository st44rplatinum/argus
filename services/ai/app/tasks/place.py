"""Find lesions marked on an earlier scan on the current one.

The registration Compare and Track use takes a point in the current scan to the
earlier one. A mark goes the other way, so this looks for the point that lands
on it. Track then carries that point back to the same lesion.
"""

from .lesion_change import measure_lesion
from .registration import transform_for


def where_now(transform, mark):
    """The current point that `transform` takes to `mark`, a point in the earlier scan.

    Newton's method. The transform is a rigid move and a gentle bend, so a
    few steps are enough. Should it not settle, the closest try counts.
    """
    import numpy as np

    mark = np.asarray(mark, dtype=float)

    def then(point):
        return np.asarray(transform.TransformPoint(tuple(map(float, point))))

    point = best = mark
    closest = np.inf
    for _ in range(20):
        off = mark - then(point)
        if np.linalg.norm(off) < closest:
            best, closest = point, np.linalg.norm(off)
        if closest < 0.01:
            break
        # how far 1 mm along each axis moves it
        steps = np.stack([then(point + half) - then(point - half) for half in np.eye(3) / 2], axis=1)
        point = point + np.linalg.lstsq(steps, off, rcond=None)[0]
    return tuple(map(float, best))


def _find(current, point, earlier, mark):
    """The marked lesion's middle in the current scan, or None if it isn't at `point`.

    The middle, so being a few mm off doesn't add up from visit to visit.
    The app measures without knowing what to look for, so a place only counts
    when that gives the same lesion.
    """
    try:
        like = measure_lesion(earlier, mark)["contrast_hu"]
        lesion = measure_lesion(current, point, like=like)
    except ValueError:
        return None
    outline = lesion["outline"]
    if not outline:
        return None

    (row1, col1), (row2, col2) = outline["long_axis"]
    middle = current.TransformContinuousIndexToPhysicalPoint(
        ((col1 + col2) / 2, (row1 + row2) / 2, float(outline["slice"]))
    )
    # a dark core in a bright rim isn't the lesion that was matched, the point may be
    for place in (middle, point):
        try:
            again = measure_lesion(current, place)
        except ValueError:
            continue
        if abs(again["long_axis_mm"] - lesion["long_axis_mm"]) <= 0.1 * lesion["long_axis_mm"]:
            return place
    return None


def run(request, progress):
    from ..dicomweb import client_for, load_series
    from ..nifti import volume_to_sitk

    client = client_for(request["dicomweb_url"])

    progress("fetching")
    current = volume_to_sitk(load_series(client, request["study_uid"], request["series_uid"]))
    earlier = volume_to_sitk(load_series(client, request["prior_study_uid"], request["prior_series_uid"]))
    transform = transform_for(request["registration_key"], current, earlier, progress)

    progress("measuring")
    places = []
    for mark in request["points"]:
        mark = tuple(map(float, mark))
        point = where_now(transform, mark)
        found = _find(current, point, earlier, mark)
        places.append({"point": list(found or point), "found": found is not None})
    return {"places": places}
