"""Follow several lesions through a patient's earlier scans.

A lesion is a point in the current scan. Registration carries that point into
each earlier scan, so lesion 2 here is lesion 2 there, and it is measured in
each scan's own pixels.
"""

from .lesion_change import measure_lesion, spread
from .registration import transform_for


def _measure(image, point, **same):
    measured = measure_lesion(image, point, **same)
    measured["spread"] = {**spread(image, point, measured["long_axis_mm"], **same), "unclear": measured["unclear"]}
    return measured


def _row(date, measured):
    return {
        "date": date,
        "seen": True,
        "volume_mm3": measured["volume_mm3"],
        "long_axis_mm": measured["long_axis_mm"],
        "short_axis_mm": measured["short_axis_mm"],
        "mean_hu": measured["mean_hu"],
        "outline": measured["outline"],
        "spread": measured["spread"],
    }


def _not_measured(date, reason):
    # not the same as not seen: it can well be there
    return {"date": date, "seen": False, "unmeasured": True, "reason": reason}


def run(request, progress):
    from ..dicomweb import client_for, load_series
    from ..nifti import volume_to_sitk

    client = client_for(request["dicomweb_url"])
    priors = sorted(request["priors"], key=lambda p: p["date"])

    progress("fetching")
    current = volume_to_sitk(load_series(client, request["study_uid"], request["series_uid"]))
    date = request.get("study_date") or "now"
    by_hand = request.get("by_hand") or []

    # the current scan first: it says what kind of lesion each one is
    lesions = []
    for number, point in enumerate(request["points"], start=1):
        point = tuple(map(float, point))
        try:
            measured = _measure(current, point)
            now = _row(date, measured)
            same = {"like": measured["contrast_hu"], "around_hu": measured["around_hu"]}
        except ValueError as exc:
            # one drawn by hand has its size from that, so the others can go on
            if number - 1 not in by_hand:
                raise
            now, same = _not_measured(date, str(exc)), None
        lesions.append({"id": number, "point": list(point), "same": same, "now": now, "rows": []})

    for index, prior in enumerate(priors, start=1):
        progress(f"scan {index} of {len(priors)}")
        image = volume_to_sitk(load_series(client, prior["study_uid"], prior["series_uid"]))
        # current point -> where that tissue was in the earlier scan
        transform = transform_for(prior["registration_key"], current, image)

        for lesion in lesions:
            then = transform.TransformPoint(tuple(lesion["point"]))
            if lesion["same"] is None:
                # whatever is here could be something else
                reason = "Argus could not measure it on the current scan, so it doesn't know what to look for here"
                lesion["rows"].append({**_not_measured(prior["date"], reason), "point": list(then)})
                continue
            try:
                lesion["rows"].append({**_row(prior["date"], _measure(image, then, **lesion["same"])),
                                       "point": list(then)})
            except ValueError as exc:
                # NotSeen: new, or too faint to tell from liver. Otherwise the
                # point fell outside that scan, or on air.
                lesion["rows"].append({"date": prior["date"], "seen": False, "reason": str(exc), "point": list(then)})

    return {
        "dates": [p["date"] for p in priors] + [date],
        "lesions": [
            {
                "id": lesion["id"],
                "measurements": lesion["rows"] + [{**lesion["now"], "point": lesion["point"]}],
            }
            for lesion in lesions
        ],
    }
