"""Measure a lesion in a prior and the current scan, matched through a registration (P7)."""

from .registration import REGISTRATIONS


SNAP_MM = 4.0
SMOOTH_MM = 1.0
EDGES = (0.4, 0.6)
NUDGE_MM = 2.0


def _snap(roi, seed, direction=0.0):
    """Move the seed up to SNAP_MM to where the lesion is clearest.

    A point near a lesion's edge reads half liver, and the half-way cut then
    has nothing to cut between. So step to the voxel that differs most from
    its surroundings, the same way the seed does (darker or brighter).
    `direction` (-1 darker, +1 brighter) says which way to look when the
    lesion's kind is already known from another scan.
    """
    import numpy as np
    import SimpleITK as sitk

    values = sitk.GetArrayFromImage(sitk.DiscreteGaussian(roi, variance=1.0))
    spacing = np.asarray(roi.GetSpacing())[::-1]
    x, y, z = seed
    difference = values - np.median(values)
    # a seed on plain liver hasn't picked a side yet; then either will do
    sign = direction or (np.sign(difference[z, y, x]) if abs(difference[z, y, x]) >= 5.0 else 0.0)
    score = sign * difference if sign else np.abs(difference)

    zz, yy, xx = np.indices(values.shape)
    near = (((zz - z) * spacing[0]) ** 2 + ((yy - y) * spacing[1]) ** 2
            + ((xx - x) * spacing[2]) ** 2) <= SNAP_MM**2
    best = np.unravel_index(np.argmax(np.where(near, score, -np.inf)), values.shape)
    return tuple(int(v) for v in best[::-1])


class NotSeen(ValueError):
    """No lesion like the one being tracked at this point."""


# an earlier scan's lesion must be this much of the current one's contrast:
# plain liver is weaker, fat or air next to the liver is stronger
SAME_LESION = (0.4, 2.5)


def measure_lesion(image, seed_point, radius_mm=20.0, like=None, margins_mm=None, edge=0.5):
    """Grow a lesion from a point, within a box around it so it cannot leak far.

    `like` is the contrast (HU against its surroundings) the same lesion has
    in another scan. With it, only a lesion of that kind counts here, and
    NotSeen is raised when there isn't one, as for a lesion that is new.

    `edge` is where between the surroundings (0) and the lesion (1) its edge
    is drawn. With `margins_mm`, even empty, also its outline on every slice, and the
    outlines of it grown by each margin (a CTV or PTV drawn around the GTV).
    """
    import numpy as np
    import SimpleITK as sitk

    from ..recist import axial_axes

    index = np.asarray(image.TransformPhysicalPointToIndex(tuple(map(float, seed_point))))
    size = np.asarray(image.GetSize())
    if np.any(index < 0) or np.any(index >= size):
        raise ValueError("point is outside this scan")
    if not 0.0 <= edge <= 1.0:
        raise ValueError("edge must be between 0.0 and 1.0")

    spacing = np.asarray(image.GetSpacing())
    radius = np.ceil(radius_mm / spacing).astype(int)
    lower = np.maximum(index - radius, 0)
    upper = np.minimum(index + radius + 1, size)

    roi = sitk.RegionOfInterest(image, [int(v) for v in upper - lower], [int(v) for v in lower])
    # in a grainy scan the raw seed voxel can miss its own threshold, and the
    # lesion comes back empty
    roi = sitk.SmoothingRecursiveGaussian(sitk.Cast(roi, sitk.sitkFloat32), SMOOTH_MM)
    seed = _snap(roi, tuple(int(v) for v in index - lower), float(np.sign(like)) if like else 0.0)
    values = sitk.GetArrayFromImage(roi)

    # Cut halfway between the lesion (around the seed) and what surrounds it
    # (the box's median). A blurred edge then counts half in, half out,
    # however blurred, so two scans of different sharpness still agree.
    z, y, x = seed[::-1]
    inside = float(np.median(values[max(z - 1, 0) : z + 2, max(y - 1, 0) : y + 2, max(x - 1, 0) : x + 2]))

    # air or gas, not tissue: nothing to measure
    if inside < -500:
        raise ValueError(f"that point is air or gas ({inside:.0f} HU), place the Probe on the lesion")

    around = float(np.median(values))
    contrast = inside - around

    if like:
        ratio = contrast / like
        if not SAME_LESION[0] <= ratio <= SAME_LESION[1]:
            raise NotSeen(f"no matching lesion here ({contrast:+.0f} HU against {like:+.0f} HU now)")

    half = around + (inside - around) * edge
    span = abs(around - inside)
    lower_hu, upper_hu = (inside - span, half) if inside < around else (half, inside + span)

    grown = sitk.ConnectedThreshold(roi, seedList=[seed], lower=lower_hu, upper=upper_hu, replaceValue=1)

    # sitk arrays are [z, y, x]
    mask = sitk.GetArrayFromImage(grown) > 0
    if not mask.any():
        raise NotSeen("too faint against the noise to measure here")
    axes = axial_axes(mask, spacing[::-1])

    result = {
        "volume_mm3": float(mask.sum() * np.prod(spacing)),
        "long_axis_mm": axes["long_mm"],
        "short_axis_mm": axes["short_mm"],
        "contrast_hu": contrast,
        # kept for older results and the panel's first column
        "diameter_mm": axes["long_mm"],
        "outline": _outline(mask, axes, lower),
    }
    if margins_mm is not None:
        result["contours"] = _contours(mask, lower, spacing, size, margins_mm)
    return result


def spread(image, point, long_axis_mm, like=None):
    """The long axis measured nine ways: the usual one, the edge drawn at 40%
    and 60%, and from six points NUDGE_MM away. A try that finds no lesion is
    skipped. `like` as for the main measurement.
    """
    import numpy as np

    point = np.asarray(point, dtype=float)
    tries = [dict(seed_point=tuple(map(float, point)), edge=edge) for edge in EDGES]
    for axis in np.eye(3):
        for sign in (-1, 1):
            tries.append(dict(seed_point=tuple(map(float, point + sign * NUDGE_MM * axis))))

    values = [float(long_axis_mm)]
    for kwargs in tries:
        try:
            values.append(float(measure_lesion(image, like=like, **kwargs)["long_axis_mm"]))
        except ValueError:
            pass
    return {"low_mm": min(values), "high_mm": max(values), "tries": len(tries) + 1, "measured": len(values)}


def _contours(mask, lower, spacing, size, margins_mm):
    """The lesion's outline on each slice, and grown by each margin in 3D.

    A plain geometric expansion, not cut back at bone or air as a CTV drawn
    by hand would be. `lower`, `spacing` and `size` are (x, y, z).
    """
    import numpy as np
    from scipy import ndimage

    from ..recist import _edge

    zyx_spacing = np.asarray(spacing, dtype=float)[::-1]
    pad = np.ceil(max(margins_mm, default=0.0) / zyx_spacing).astype(int) + 1
    grown = np.pad(mask, [(int(p), int(p)) for p in pad])
    # mm from each voxel to the lesion
    distance = ndimage.distance_transform_edt(~grown, sampling=zyx_spacing) if margins_mm else None
    start = np.asarray(lower)[::-1] - pad
    rows, columns = int(size[1]), int(size[0])

    contours = []
    for margin in (0.0, *margins_mm):
        region = grown if margin == 0 else distance <= margin
        for z in np.flatnonzero(region.any(axis=(1, 2))):
            slice_ = int(z + start[0])
            if not 0 <= slice_ < size[2]:
                continue
            edge = _edge(region[z]) + start[1:]
            inside = (edge[:, 0] >= 0) & (edge[:, 0] < rows) & (edge[:, 1] >= 0) & (edge[:, 1] < columns)
            contours.append({
                "margin_mm": float(margin),
                "slice": slice_,
                "edge": edge[inside].astype(int).tolist(),
            })
    return contours


def shift(measured, offset):
    """Move what measure_lesion found in a cropped box into the whole scan.

    `offset` is where the box starts, as (slice, row, column).
    """
    dz, dy, dx = offset
    outline = measured.get("outline")
    if outline:
        outline["slice"] += dz
        outline["edge"] = [[row + dy, column + dx] for row, column in outline["edge"]]
        outline["long_axis"] = [[row + dy, column + dx] for row, column in outline["long_axis"]]
    for contour in measured.get("contours", []):
        contour["slice"] += dz
        contour["edge"] = [[row + dy, column + dx] for row, column in contour["edge"]]
    return measured


def _outline(mask, axes, lower):
    """What grew on the long axis slice, so a leak shows, in the scan's own voxels.

    The mask is the box cut around the point, so `lower` (x, y, z) is added
    back to reach (slice, row, column) of the whole scan.
    """
    from ..recist import _edge

    z = axes["slice"]
    if z is None:
        return None
    dx, dy, dz = (int(v) for v in lower)
    return {
        "slice": z + dz,
        "edge": [[int(row) + dy, int(col) + dx] for row, col in _edge(mask[z])],
        "long_axis": [[row + dy, col + dx] for _, row, col in axes["long_ends_zyx"]],
    }


def _change(before, after):
    return (after - before) / before * 100.0 if before > 0 else None


def run(request, progress):
    import SimpleITK as sitk

    from ..dicomweb import client_for, load_series
    from ..nifti import volume_to_sitk

    transform_path = REGISTRATIONS / f"{request['registration_key']}.h5"
    if not transform_path.is_file():
        raise ValueError("no registration for this pair yet, run Register first")
    transform = sitk.ReadTransform(str(transform_path))

    client = client_for(request["dicomweb_url"])

    progress("fetching")
    current = volume_to_sitk(load_series(client, request["study_uid"], request["series_uid"]))
    prior = volume_to_sitk(load_series(client, request["prior_study_uid"], request["prior_series_uid"]))

    # registration maps current points to prior points
    current_point = tuple(map(float, request["point"]))
    prior_point = transform.TransformPoint(current_point)

    progress("measuring")
    now = measure_lesion(current, current_point)
    before = measure_lesion(prior, prior_point)

    # The wrong way, kept as a control: measured in the warped prior, the
    # deformable step has already absorbed some of the growth.
    warped = sitk.Resample(prior, current, transform, sitk.sitkLinear, -1024.0, sitk.sitkFloat32)
    warped_before = measure_lesion(warped, current_point)

    return {
        "point_current": list(current_point),
        "point_prior": list(prior_point),
        "current": now,
        "prior": before,
        "change_percent": _change(before["volume_mm3"], now["volume_mm3"]),
        "warped_prior": warped_before,
        "warped_change_percent": _change(warped_before["volume_mm3"], now["volume_mm3"]),
    }
