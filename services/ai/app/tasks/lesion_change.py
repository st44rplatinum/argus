"""Measure a lesion in a prior and the current scan, matched through a registration (P7)."""

from .registration import REGISTRATIONS


SNAP_MM = 4.0
SMOOTH_MM = 1.0
EDGES = (0.4, 0.6)
NUDGE_MM = 2.0
RIM_MM = 2.0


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

# boxes for a lesion too big for the usual one, up to about 65 and 115 mm across
WIDE_MM = (35.0, 60.0)
# a lesion ending this close to its box may go on outside it
EDGE_MM = 2.0
# contrast this many times the noise is a lesion, less can be the noise itself:
# the strongest speck near the point often reaches 3
CLEAR = 3.5
# pixels closer than this can share the same grain, and then differ too little
GRAIN_MM = 8.0
# liver differs by less than this between contrast phases, liver and fat by more
# liver differs by less than this between contrast phases, liver and fat by more
SAME_SURROUNDINGS = 75.0
# balls to fill the lung with. one has to be too big to fit inside the tumour
BALLS_MM = (10.0, 15.0, 20.0, 30.0, 40.0)
# darker than this is lung or air
LUNG_HU = -500.0


def _noise(values, column_mm):
    """The noise in HU, from pixels GRAIN_MM apart, which are mostly the same tissue."""
    import numpy as np

    step = max(1, int(GRAIN_MM / column_mm))
    return float(np.median(np.abs(values[:, :, step:] - values[:, :, :-step]))) * 1.4826 / 2**0.5


def _reaches(mask, spacing_zyx):
    """Whether a mask comes within EDGE_MM of a side of its box."""
    import numpy as np

    for axis, step in enumerate(spacing_zyx):
        near = int(np.ceil(EDGE_MM / step))
        side = np.moveaxis(mask, axis, 0)
        if side[:near].any() or side[-near:].any():
            return True
    return False


def _piece(mask, where):
    """The connected piece of a mask with the most of `where` in it, None if none has any."""
    import numpy as np
    from scipy import ndimage

    labels, _ = ndimage.label(mask)
    found = labels[mask & where]
    return labels == np.bincount(found).argmax() if found.size else None


def _box(image, index, radius_mm, smooth_mm=SMOOTH_MM):
    """The box around a voxel, smoothed, and where it starts, as (x, y, z)."""
    import numpy as np
    import SimpleITK as sitk

    radius = np.ceil(radius_mm / np.asarray(image.GetSpacing())).astype(int)
    lower = np.maximum(index - radius, 0)
    upper = np.minimum(index + radius + 1, np.asarray(image.GetSize()))
    roi = sitk.RegionOfInterest(image, [int(v) for v in upper - lower], [int(v) for v in lower])
    # in a grainy scan the raw seed voxel can miss its own threshold, and the
    # lesion comes back empty
    return sitk.SmoothingRecursiveGaussian(sitk.Cast(roi, sitk.sitkFloat32), smooth_mm), lower


def _ball(spacing):
    """A ball 2 mm in radius, in voxels. On slices of 4 mm or more it is one slice thick,
    because over three of them it would take off thin lesions too.
    """
    import numpy as np

    return [int(np.ceil(2.0 / step)) if step < 4 else 0 for step in spacing]


def _wide(image, index, seed, like, around_hu, edge, smooth_mm):
    """A lesion too big for the usual box: (mask, lower, contrast, around), or None.

    Most of that box is lesion, so its median says nothing about what is
    around it. So the other way round: first the piece of tissue the seed is
    in, then what lies a few mm outside that. None when no box holds the
    piece, which is plain liver, or a lesion that looks like what it touches.
    Also None when it is too faint for the noise left after `smooth_mm`.
    """
    import numpy as np
    import SimpleITK as sitk
    from scipy import ndimage

    from ..recist import axial_axes

    spacing = np.asarray(image.GetSpacing())
    for radius_mm in WIDE_MM:
        roi, lower = _box(image, index, radius_mm, smooth_mm)
        values = sitk.GetArrayFromImage(roi)
        band = max(5.0, 2.5 * _noise(sitk.GetArrayFromImage(_box(image, seed, 20.0, smooth_mm)[0]), spacing[0]))
        from_seed = [(np.arange(n) - at) * step for n, at, step in zip(values.shape, (seed - lower)[::-1], spacing[::-1])]
        near = sum(d**2 for d in np.meshgrid(*from_seed, indexing="ij", sparse=True)) <= SNAP_MM**2
        inside = float(np.median(values[near]))

        # fill pinholes, then drop what is thinner than 4 mm: vessels, and the
        # liver's blurred surface, which can have the lesion's own HU
        piece = sitk.BinaryThreshold(roi, inside - band, inside + band)
        piece = sitk.BinaryMorphologicalClosing(piece, [1, 1, 1])
        piece = sitk.BinaryMorphologicalOpening(piece, _ball(spacing))
        core = _piece(sitk.GetArrayFromImage(piece) > 0, near)
        if core is None:
            return None
        if not _reaches(core, spacing[::-1]):
            break
    else:
        return None

    away = ndimage.distance_transform_edt(~core, sampling=spacing[::-1])
    # the edge is blurred, so in a clear lesion the piece ends further inside it,
    # often more than 3 mm on thick slices, so look and grow further out
    clear = abs(np.median(values[(away > 3) & (away <= 8)]) - inside) > 5 * band
    reach = 6.0 if clear else 3.0
    shell = values[(away > reach) & (away <= reach + 5)]
    # it can touch liver on one side and fat on the other, so each side is cut
    # halfway to its own neighbour
    sides = {}
    for side, part in (("up", shell[shell > inside]), ("down", shell[shell <= inside])):
        if part.size > 0.1 * shell.size:
            sides[side] = float(np.median(part))
    brighter = like < 0 if like else (shell > inside).sum() > (shell <= inside).sum()
    around = sides.get("up" if brighter else "down")
    if around is None:
        return None

    contrast = inside - around
    # a band that reaches past halfway takes in what is around the lesion too,
    # and the piece comes out too big
    if abs(contrast) < 2 * band:
        return None
    if like and not SAME_LESION[0] <= contrast / like <= SAME_LESION[1]:
        return None
    # a whole kidney in fat can have the contrast of a lesion in liver
    if around_hu is not None and abs(around - around_hu) > SAME_SURROUNDINGS:
        return None

    lower_hu = inside + (sides["down"] - inside) * (1 - edge) if "down" in sides else inside - abs(contrast)
    upper_hu = inside + (sides["up"] - inside) * (1 - edge) if "up" in sides else inside + abs(contrast)
    tissue = (values >= lower_hu) & (values <= upper_hu)
    # never further than that from the piece, so it can't leak. the ends of a long
    # clear one are further out, so there twice that, but only where it is thick
    mask = _piece(tissue & (away <= (2 * reach if clear else reach)), core)
    if clear and mask is not None:
        mask = _piece(mask & (_thick(mask, spacing, 0.4)[0] | (away <= 3)), core)
    if mask is None:
        return None

    # what goes on well past that is a vessel, or something it touches. its
    # first bit is in the mask, so take that off again
    beyond = sitk.BinaryMorphologicalOpening(
        sitk.GetImageFromArray((tissue & (away <= 3 * reach)).astype(np.uint8)), _ball(spacing))
    beyond = _piece((sitk.GetArrayFromImage(beyond) > 0) | core, core) & (away > 2 * reach)
    if beyond.any():
        whole_mm = axial_axes(mask, spacing[::-1])["long_mm"]
        lump = _thick(mask, spacing, 0.7, 0.0)[0]
        without = _piece(mask & (lump | (_away(beyond, spacing) > 3 * reach + 1)), core)
        if without is None:
            return None
        long_mm = axial_axes(without, spacing[::-1])["long_mm"]
        # still a lot longer than its thick part, so more of the vessel can be left
        if axial_axes(lump, spacing[::-1])["long_mm"] < 0.75 * long_mm:
            return None
        # too much for a vessel is an organ, and then this can take off the lesion's own edge
        if beyond.sum() > 0.25 * mask.sum() and long_mm < 0.9 * whole_mm:
            return None
        mask = without

    # a thick vessel can be in the piece itself, and then the size is wrong
    lump, _ = _thick(mask, spacing, 0.5)
    if axial_axes(lump, spacing[::-1])["long_mm"] < 0.9 * axial_axes(mask, spacing[::-1])["long_mm"]:
        return None
    return mask, lower, contrast, around

def _within(shape, centre, spacing, radius_mm):
    """The voxels of a box within radius_mm of one of them, centre and spacing as (x, y, z)."""
    import numpy as np

    steps = [(np.arange(n) - at) * step for n, at, step in zip(shape, centre[::-1], spacing[::-1])]
    return sum(d**2 for d in np.meshgrid(*steps, indexing="ij", sparse=True)) <= radius_mm**2


def _away(mask, spacing):
    """How far each voxel is from a mask in mm, 0 or less inside it."""
    import numpy as np
    import SimpleITK as sitk

    image = sitk.GetImageFromArray(mask.astype(np.uint8))
    image.SetSpacing([float(step) for step in spacing])
    return sitk.GetArrayFromImage(
        sitk.SignedMaurerDistanceMap(image, insideIsPositive=False, squaredDistance=False, useImageSpacing=True))


def _thick(mask, spacing, share, spare_mm=1.0):
    """A mask without what is thinner than a share of its thickest part, and how deep that part is in mm.
    `spare_mm` leaves a little more on, so that a plain lump keeps all of its edge.
    """
    import numpy as np
    from scipy import ndimage

    # only the part of the box it is in, which is a lot faster
    part = ndimage.find_objects(mask.astype(np.uint8))[0]
    whole = np.pad(ndimage.binary_fill_holes(mask[part]), 1)
    deep = _away(~whole, spacing)
    most = float(deep.max())
    kept = np.zeros_like(mask)
    kept[part] = (whole & (_away(deep > share * most, spacing) <= share * most + spare_mm))[1:-1, 1:-1, 1:-1]
    return kept, most


def _one_lump(mask, long_mm, spacing):
    """Whether a mask is one lump, and not one with a big vessel running into it."""
    from ..recist import axial_axes

    lump, deep = _thick(mask, spacing, 0.7)
    return long_mm <= 5.5 * deep and axial_axes(lump, spacing[::-1])["long_mm"] >= 0.8 * long_mm


def _on_wall(image, index, like, edge):
    """A lung tumour that touches the chest wall: (mask, lower, contrast, around), or None.

    The wall has the tumour's own HU, so only the shape tells them apart. A ball
    rolled along the wall from outside the lung stays in the wall if it is too big
    to fit inside the tumour, and the tissue it can't reach is the tumour. Which
    ball is big enough isn't known, so two in a row must agree on the size.
    """
    import numpy as np
    import SimpleITK as sitk

    from ..recist import axial_axes

    spacing = np.asarray(image.GetSpacing())
    roi, lower = _box(image, index, WIDE_MM[-1])
    values = sitk.GetArrayFromImage(roi)
    # the point itself: _snap can move it into the wall
    near = _within(values.shape, index - lower, spacing, SNAP_MM)
    close = _within(values.shape, index - lower, spacing, BALLS_MM[-1])

    # the lung next to it, not the air outside the body
    lung = _piece(values < LUNG_HU, close)
    if lung is None or lung.mean() < 0.1:
        return None
    around = float(np.median(values[lung]))
    contrast = float(np.median(values[near & (values > LUNG_HU)])) - around
    if like and not SAME_LESION[0] <= contrast / like <= SAME_LESION[1]:
        return None
    tissue = values >= around + contrast * edge
    to_lung = _away(_piece(~tissue, close), spacing)

    before = None
    for ball in BALLS_MM:
        # where the ball's centre fits, then the tissue it can't reach from there
        room = to_lung > ball
        if not room.any():
            return None
        left = tissue & (_away(room, spacing) > ball)

        # without what is thinner than 4 mm, as in _wide
        thick = sitk.BinaryMorphologicalOpening(
            sitk.GetImageFromArray(left.astype(np.uint8)), [int(np.ceil(2.0 / step)) for step in spacing])
        core = _piece(sitk.GetArrayFromImage(thick) > 0, near)
        mask = None if core is None else left & (_away(core, spacing) <= 3)
        if mask is None or _reaches(mask, spacing[::-1]):
            before = None
            continue

        long_mm = axial_axes(mask, spacing[::-1])["long_mm"]
        if before and abs(long_mm - before) <= 0.1 * long_mm:
            return (mask, lower, contrast, around) if _one_lump(mask, long_mm, spacing) else None
        before = long_mm
    return None

def measure_lesion(image, seed_point, radius_mm=20.0, like=None, margins_mm=None, edge=0.5, around_hu=None,
                   mean_hu=True):
    """Grow a lesion from a point, within a box around it so it cannot leak far.
    One too big for that box is measured by _wide.

    `like` is the contrast (HU against its surroundings) the same lesion has
    in another scan. With it, only a lesion of that kind counts here, and
    NotSeen is raised when there isn't one, as for a lesion that is new.
    `around_hu` is what its surroundings are there, for a big one.

    `unclear` in the result means it reaches the edge of the box or barely
    stands out from the noise, so its size can be wrong.

    `edge` is where between the surroundings (0) and the lesion (1) its edge
    is drawn. With `margins_mm`, even empty, also its outline on every slice, and
    the CTV and PTV around it (see _contours). Without `mean_hu` its average
    HU is left out, for when only the size matters.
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
    roi, lower = _box(image, index, radius_mm)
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

    unclear = abs(contrast) < max(5.0, CLEAR * _noise(values, spacing[0]))

    matches = not like or SAME_LESION[0] <= contrast / like <= SAME_LESION[1]
    if matches:
        half = around + (inside - around) * edge
        span = abs(around - inside)
        lower_hu, upper_hu = (inside - span, half) if inside < around else (half, inside + span)

        grown = sitk.ConnectedThreshold(roi, seedList=[seed], lower=lower_hu, upper=upper_hu, replaceValue=1)

        # sitk arrays are [z, y, x]
        mask = sitk.GetArrayFromImage(grown) > 0
        unclear = unclear or _reaches(mask, spacing[::-1])

    if unclear:
        # a faint one stands out better when smoothed more
        for smooth_mm in (SMOOTH_MM, 2 * SMOOTH_MM):
            found = _wide(image, index, lower + seed, like, around_hu, edge, smooth_mm)
            if found:
                break
        else:
            found = _on_wall(image, index, like, edge)
        if found:
            mask, lower, contrast, around = found
            matches, unclear = True, False

    if not matches:
        raise NotSeen(f"no matching lesion here ({contrast:+.0f} HU against {like:+.0f} HU now)")
    if not mask.any():
        raise NotSeen("too faint against the noise to measure here")
    axes = axial_axes(mask, spacing[::-1])

    result = {
        "volume_mm3": float(mask.sum() * np.prod(spacing)),
        "long_axis_mm": axes["long_mm"],
        "short_axis_mm": axes["short_mm"],
        "contrast_hu": contrast,
        "around_hu": around,
        "unclear": unclear,
        # kept for older results and the panel's first column
        "diameter_mm": axes["long_mm"],
        "outline": _outline(mask, axes, lower),
    }
    if mean_hu:
        result["mean_hu"] = _mean_hu(image, mask, lower)
    if margins_mm is not None:
        result["contours"] = _contours(mask, lower, spacing, size, margins_mm, image.GetDirection())
    return result


def spread(image, point, long_axis_mm, like=None, around_hu=None):
    """The long axis measured nine ways: the usual one, the edge drawn at 40%
    and 60%, and from six points NUDGE_MM away. A try that finds no lesion is
    skipped. `like` and `around_hu` as for the main measurement.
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
            again = measure_lesion(image, like=like, around_hu=around_hu, mean_hu=False, **kwargs)
            values.append(float(again["long_axis_mm"]))
        except ValueError:
            pass
    return {"low_mm": min(values), "high_mm": max(values), "tries": len(tries) + 1, "measured": len(values)}


def _mean_hu(image, mask, lower):
    """the lesion's average HU, from the scan's own values, not the smoothed ones.

    its rim is left out, because it is blurred together with what is around it:
    the outer 2 mm, or one voxel where that is more. a small lesion is nearly
    all rim, so there it is the deeper half that counts.
    """
    import numpy as np
    import SimpleITK as sitk
    from scipy import ndimage

    size = [int(n) for n in mask.shape[::-1]]
    values = sitk.GetArrayFromImage(sitk.RegionOfInterest(image, size, [int(v) for v in lower]))
    step = np.asarray(image.GetSpacing())[::-1]
    # how deep each voxel is, 1 being the end of the rim. padded, because the
    # box can cut through the lesion
    depth = ndimage.distance_transform_edt(np.pad(mask, 1), sampling=step / np.maximum(step, RIM_MM))[1:-1, 1:-1, 1:-1]
    return float(values[depth > min(1.0, depth.max() / 2)].mean())


def _sides(direction, margins):
    """Six margins (R, L, A, P, S, I) as (plus, minus) mm along each array axis (z, y, x).

    `direction` is the image's: column k is where index axis k points in the
    patient, +x left, +y back, +z head. Scans can be stored flipped, so its
    sign says which side a higher index is on.
    """
    import numpy as np

    right, left, front, back, head, feet = (float(m) for m in margins)
    # the same all round needs no directions, so a tilted scan can have it
    if len(set(margins)) == 1:
        return [(right, right)] * 3

    towards = [(left, right), (back, front), (head, feet)]
    columns = np.asarray(direction, dtype=float).reshape(3, 3).T
    sides = []
    for column in columns[::-1]:
        axis = int(np.argmax(np.abs(column)))
        if abs(column[axis]) < 0.999:
            raise ValueError("this scan is tilted, so margins must be the same in every direction")
        plus, minus = towards[axis]
        sides.append((plus, minus) if column[axis] > 0 else (minus, plus))
    return sides


def _grow(mask, spacing, sides):
    """Grow a mask by (plus, minus) mm along each array axis, round in between.

    The shape is eight eighths of ellipsoids, a ball when all sides agree.
    """
    import numpy as np
    from scipy import signal

    squares = 0.0
    for axis, (step, (plus, minus)) in enumerate(zip(spacing, sides)):
        k = int(np.ceil(max(plus, minus) / step))
        d = np.arange(-k, k + 1) * step
        t = np.where(d >= 0, d / max(plus, 1e-6), -d / max(minus, 1e-6))
        squares = squares + (t**2).reshape([-1 if i == axis else 1 for i in range(3)])
    # a voxel exactly on the margin is in, whatever the rounding says
    egg = squares <= 1 + 1e-9
    # an FFT leaves crumbs everywhere, so not > 0
    return signal.fftconvolve(mask.astype(np.float32), egg.astype(np.float32), mode="same") > 0.5


def _contours(mask, lower, spacing, size, margins_mm, direction):
    """The lesion's outline on each slice (GTV), and grown in 3D: the CTV from
    the GTV, the PTV from the CTV.

    `margins_mm` holds up to two lists of six, right, left, front, back, head
    and feet. A ring whose six are 0 is the one inside it, so it is left out.
    A plain geometric expansion, not cut back at bone or air as a CTV drawn
    by hand would be. `lower`, `spacing` and `size` are (x, y, z).
    """
    import numpy as np

    from ..recist import _edge

    zyx_spacing = np.asarray(spacing, dtype=float)[::-1]
    rings = [(name, _sides(direction, six)) for name, six in zip(("CTV", "PTV"), margins_mm) if any(six)]
    furthest = sum((np.max(sides, axis=1) for _, sides in rings), np.zeros(3))
    pad = np.ceil(furthest / zyx_spacing).astype(int) + 1
    region = np.pad(mask, [(int(p), int(p)) for p in pad])
    start = np.asarray(lower)[::-1] - pad
    rows, columns = int(size[1]), int(size[0])

    contours = []
    for name, sides in [("GTV", None), *rings]:
        if sides:
            region = _grow(region, zyx_spacing, sides)
        for z in np.flatnonzero(region.any(axis=(1, 2))):
            slice_ = int(z + start[0])
            if not 0 <= slice_ < size[2]:
                continue
            edge = _edge(region[z]) + start[1:]
            inside = (edge[:, 0] >= 0) & (edge[:, 0] < rows) & (edge[:, 1] >= 0) & (edge[:, 1] < columns)
            contours.append({
                "ring": name,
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
