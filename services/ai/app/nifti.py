"""Volume to NIfTI, for models that only speak NIfTI.

The inverse of scripts/nifti_to_dicom.py, and the same warning applies: get
the direction wrong and the segmentation comes back mirrored, which on a
roughly symmetric abdomen looks entirely reasonable.

SimpleITK is handed LPS and writes RAS, so the conversion is its problem
rather than ours.
"""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk


def volume_to_sitk(volume) -> sitk.Image:
    """A Volume as a SimpleITK image, geometry intact."""
    return _place(sitk.GetImageFromArray(volume.array.astype(np.float32)), volume)


def crop_to_sitk(volume, point, radius_mm: float) -> tuple[sitk.Image, tuple[int, int, int]]:
    """The box within radius_mm of a point, as a SimpleITK image.

    A whole scan as float32 is hundreds of MB; one lesion needs a few MB.
    Also returns where the box starts in the whole volume, as (slice, row,
    column), to move what is found in it back.
    """
    # geometry only, for the point's index
    whole = _place(sitk.Image(1, 1, 1, sitk.sitkFloat32), volume)
    centre = np.rint(whole.TransformPhysicalPointToContinuousIndex(tuple(map(float, point)))[::-1]).astype(int)
    shape = np.asarray(volume.shape)
    if np.any(centre < 0) or np.any(centre >= shape):
        raise ValueError("point is outside this scan")

    reach = np.ceil(radius_mm / np.asarray(volume.spacing, dtype=float)).astype(int)
    lower = np.maximum(centre - reach, 0)
    upper = np.minimum(centre + reach + 1, shape)
    part = volume.array[lower[0] : upper[0], lower[1] : upper[1], lower[2] : upper[2]]

    image = _place(sitk.GetImageFromArray(part.astype(np.float32)), volume)
    image.SetOrigin(whole.TransformContinuousIndexToPhysicalPoint(tuple(float(v) for v in lower[::-1])))
    return image, tuple(int(v) for v in lower)


def _place(image: sitk.Image, volume) -> sitk.Image:
    """Give an image the volume's spacing, origin and direction."""
    # Volume.spacing is (z, y, x); sitk wants (x, y, z).
    z_spacing, row_spacing, column_spacing = volume.spacing
    image.SetSpacing((float(column_spacing), float(row_spacing), float(z_spacing)))
    image.SetOrigin(tuple(float(v) for v in volume.origin))

    # ImageOrientationPatient is [direction of increasing column index,
    # direction of increasing row index]. The slice axis is their cross
    # product — the same normal the slice ordering already relies on.
    orientation = np.array(volume.orientation, dtype=np.float64)
    axis_x = orientation[0:3]
    axis_y = orientation[3:6]
    axis_z = np.cross(axis_x, axis_y)

    # sitk wants the 3x3 row-major, with column k the direction of axis k.
    direction = np.column_stack([axis_x, axis_y, axis_z])
    image.SetDirection(tuple(direction.flatten()))

    return image


def sitk_like(reference: sitk.Image, array: np.ndarray) -> sitk.Image:
    """An array wearing another image's geometry."""
    image = sitk.GetImageFromArray(array)
    image.CopyInformation(reference)
    return image
