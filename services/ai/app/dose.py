
"""Retrieve and assemble a DICOM RTDOSE series from PACS.

The dose is kept on its native RTDOSE grid. It is never resampled onto
the CT grid.

Supports:
- DICOMweb series discovery and retrieval.
- DoseUnits == GY.
- DoseSummationType == PLAN.
- FrameOfReferenceUID validation against the CT.
- DoseGridScaling conversion to Gy.
- Relative GridFrameOffsetVector offsets.
- Absolute patient Z positions for standard axial orientation.
- Descending frame reversal with corresponding origin correction.
- Uniform frame-spacing validation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from dicomweb_client.api import DICOMwebClient
from pydicom.dataset import Dataset
from pydicom.uid import RTDoseStorage


# Geometry tolerances, in mm.
POSITION_EPSILON_MM = 1e-4
SPACING_TOLERANCE_MM = 1e-2
ORIENTATION_TOLERANCE = 1e-4


class DoseError(RuntimeError):
    """Raised when an RTDOSE cannot be retrieved or validated."""


class NoDose(DoseError):
    """The study has no dose at all, which is normal."""


@dataclass(frozen=True)
class DoseVolume:
    """An RTDOSE volume expressed in Gy, preserving native geometry.

    Array convention:
        (frames, rows, columns)

    Spacing convention:
        (z, y, x), in mm.

    Origin:
        Patient-space coordinate of the first frame's first pixel
        after any required frame reversal.

    Orientation:
        Original DICOM ImageOrientationPatient values.

    Grid frame offsets:
        Physical distances along the slice normal, starting at zero
        and increasing in the returned frame order.
    """

    gy: np.ndarray

    spacing: tuple[float, float, float]
    origin: tuple[float, float, float]
    orientation: tuple[float, ...]

    grid_frame_offsets: tuple[float, ...]

    study_uid: str
    series_uid: str
    sop_uid: str
    frame_of_reference_uid: str

    modality: str = "RTDOSE"
    dose_units: str = "GY"
    dose_summation_type: str = "PLAN"

    slices_reversed: bool = False

    # the program that wrote the file, empty when it doesn't say
    made_by: str = ""

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.gy.shape

    @property
    def frame_count(self) -> int:
        return self.gy.shape[0]


def _validate_orientation(
    orientation: np.ndarray,
) -> np.ndarray:
    """Validate DICOM direction cosines."""

    if orientation.shape != (6,):
        raise DoseError(
            "ImageOrientationPatient must contain six values."
        )

    if not np.all(np.isfinite(orientation)):
        raise DoseError("Non-finite ImageOrientationPatient.")

    row = orientation[:3]
    column = orientation[3:6]

    if not np.isclose(
        np.linalg.norm(row), 1.0, atol=ORIENTATION_TOLERANCE
    ):
        raise DoseError("Invalid row direction cosine.")

    if not np.isclose(
        np.linalg.norm(column), 1.0, atol=ORIENTATION_TOLERANCE
    ):
        raise DoseError("Invalid column direction cosine.")

    if not np.isclose(
        np.dot(row, column), 0.0, atol=ORIENTATION_TOLERANCE
    ):
        raise DoseError("Image orientation vectors are not orthogonal.")

    return np.cross(row, column)


def search_for_series(
    client: DICOMwebClient,
    study_uid: str,
) -> list[Dataset]:
    """Find RTDOSE series in a study.

    Returns DICOMweb series metadata containing SeriesInstanceUID.
    """

    try:
        results = client.search_for_series(
            study_instance_uid=study_uid,
            search_filters={"Modality": "RTDOSE"},
        )
    except Exception as exc:
        raise DoseError(f"RTDOSE series search failed: {exc}") from exc

    matching = []

    for item in results:
        # DICOMweb search answers in JSON, not as datasets
        result = Dataset.from_json(item) if isinstance(item, dict) else item
        if str(getattr(result, "Modality", "")) != "RTDOSE":
            continue

        series_uid = str(
            getattr(result, "SeriesInstanceUID", "")
        )

        if series_uid:
            matching.append(result)

    return matching


def _validate_frame_of_reference(
    dataset: Dataset,
    expected_frame_of_reference_uid: str | None,
) -> str:
    """Validate the dose against the CT frame of reference."""

    frame_uid = str(
        getattr(dataset, "FrameOfReferenceUID", "")
    )

    if not frame_uid:
        raise DoseError("Missing FrameOfReferenceUID.")

    if (
        expected_frame_of_reference_uid is not None
        and frame_uid != expected_frame_of_reference_uid
    ):
        raise DoseError(
            "The dose was planned on another scan "
            "(its FrameOfReferenceUID does not match the CT's)."
        )

    return frame_uid


def _made_by(dataset: Dataset) -> str:
    """maker and model, e.g. "Varian Medical Systems Eclipse"."""

    names = [
        str(getattr(dataset, keyword, "") or "").strip()
        for keyword in ("Manufacturer", "ManufacturerModelName")
    ]
    return " ".join(name for name in names if name)


def _assemble(dataset: Dataset) -> DoseVolume:
    """Validate and assemble one RTDOSE DICOM instance."""

    if str(getattr(dataset, "Modality", "")) != "RTDOSE":
        raise DoseError("Instance modality is not RTDOSE.")

    if str(getattr(dataset, "SOPClassUID", "")) != str(RTDoseStorage):
        raise DoseError("Instance is not RTDOSE Storage.")

    if str(getattr(dataset, "DoseUnits", "")) != "GY":
        raise DoseError(
            f"Expected DoseUnits='GY', got "
            f"{getattr(dataset, 'DoseUnits', None)!r}."
        )

    if str(getattr(dataset, "DoseSummationType", "")) != "PLAN":
        raise DoseError(
            f"Expected DoseSummationType='PLAN', got "
            f"{getattr(dataset, 'DoseSummationType', None)!r}."
        )

    try:
        scaling = float(dataset.DoseGridScaling)
    except (AttributeError, TypeError, ValueError) as exc:
        raise DoseError("Missing or invalid DoseGridScaling.") from exc

    if not np.isfinite(scaling) or scaling <= 0:
        raise DoseError("DoseGridScaling must be positive and finite.")

    try:
        origin = np.asarray(
            dataset.ImagePositionPatient,
            dtype=np.float64,
        )
        orientation = np.asarray(
            dataset.ImageOrientationPatient,
            dtype=np.float64,
        )
        pixel_spacing = np.asarray(
            dataset.PixelSpacing,
            dtype=np.float64,
        )
        offsets = np.asarray(
            dataset.GridFrameOffsetVector,
            dtype=np.float64,
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise DoseError(f"Missing or invalid dose geometry: {exc}") from exc

    if origin.shape != (3,) or not np.all(np.isfinite(origin)):
        raise DoseError("Invalid ImagePositionPatient.")

    normal = _validate_orientation(orientation)

    if pixel_spacing.shape != (2,):
        raise DoseError("Invalid PixelSpacing.")

    if (
        not np.all(np.isfinite(pixel_spacing))
        or np.any(pixel_spacing <= 0)
    ):
        raise DoseError("PixelSpacing must be positive and finite.")

    if offsets.ndim != 1 or len(offsets) == 0:
        raise DoseError("Invalid GridFrameOffsetVector.")

    if not np.all(np.isfinite(offsets)):
        raise DoseError("GridFrameOffsetVector contains non-finite values.")

    try:
        number_of_frames = int(
            getattr(dataset, "NumberOfFrames", 1)
        )
    except (TypeError, ValueError) as exc:
        raise DoseError("Invalid NumberOfFrames.") from exc

    if number_of_frames < 1 or len(offsets) != number_of_frames:
        raise DoseError(
            "GridFrameOffsetVector length does not match NumberOfFrames."
        )

    try:
        pixels = dataset.pixel_array.astype(np.float32)
    except Exception as exc:
        raise DoseError(f"Cannot decode RTDOSE pixels: {exc}") from exc

    if pixels.ndim == 2:
        if number_of_frames != 1:
            raise DoseError("Dose pixel frame count mismatch.")
        pixels = pixels[np.newaxis, :, :]

    if pixels.ndim != 3 or pixels.shape[0] != number_of_frames:
        raise DoseError("Invalid RTDOSE pixel array dimensions.")

    if not np.all(np.isfinite(pixels)):
        raise DoseError("RTDOSE pixel array contains non-finite values.")

    # GridFrameOffsetVector has two supported interpretations:
    #
    # Relative:
    #   First offset is zero. Remaining values are distances along
    #   the image plane normal.
    #
    # Absolute:
    #   Standard axial orientation, with first offset equal to
    #   ImagePositionPatient[2]. Values represent patient Z positions.

    if np.isclose(
        offsets[0], 0.0, atol=POSITION_EPSILON_MM
    ):
        physical_offsets = offsets.copy()

    elif (
        np.allclose(
            orientation,
            [1, 0, 0, 0, 1, 0],
            atol=ORIENTATION_TOLERANCE,
        )
        and np.isclose(
            offsets[0],
            origin[2],
            atol=POSITION_EPSILON_MM,
        )
    ):
        physical_offsets = offsets - offsets[0]

    else:
        raise DoseError(
            "Unsupported GridFrameOffsetVector interpretation. "
            "Expected relative offsets starting at zero, or absolute "
            "Z positions with standard axial orientation."
        )

    # one plane has no thickness, so it can't be placed between CT slices
    if number_of_frames == 1:
        raise DoseError("The dose has a single slice.")

    else:
        differences = np.diff(physical_offsets)

        if np.any(
            np.abs(differences) <= POSITION_EPSILON_MM
        ):
            raise DoseError("Duplicate RTDOSE frame positions.")

        if np.all(differences < 0):
            slices_reversed = True

            # New first frame is the original last frame.
            # Move the patient-space origin accordingly.
            origin = origin + physical_offsets[-1] * normal

            pixels = pixels[::-1, :, :]

            physical_offsets = (
                physical_offsets[::-1] - physical_offsets[-1]
            )

            differences = np.diff(physical_offsets)

        elif np.all(differences > 0):
            slices_reversed = False

        else:
            raise DoseError(
                "GridFrameOffsetVector is not monotonically "
                "increasing or decreasing."
            )

        slice_spacing = float(np.mean(differences))

        if not np.allclose(
            differences,
            slice_spacing,
            rtol=0.0,
            atol=SPACING_TOLERANCE_MM,
        ):
            raise DoseError(
                "Nonuniform RTDOSE slice spacing is not supported. "
                f"Spacing range: {differences.min():.4f}-"
                f"{differences.max():.4f} mm."
            )

    # Stored integer values -> physical dose in Gy.
    gy = pixels * np.float32(scaling)

    return DoseVolume(
        gy=gy,
        spacing=(
            slice_spacing,
            float(pixel_spacing[0]),
            float(pixel_spacing[1]),
        ),
        origin=(
            float(origin[0]),
            float(origin[1]),
            float(origin[2]),
        ),
        orientation=tuple(float(v) for v in orientation),
        grid_frame_offsets=tuple(
            float(v) for v in physical_offsets
        ),
        study_uid=str(dataset.StudyInstanceUID),
        series_uid=str(dataset.SeriesInstanceUID),
        sop_uid=str(dataset.SOPInstanceUID),
        frame_of_reference_uid=str(dataset.FrameOfReferenceUID),
        slices_reversed=slices_reversed,
        made_by=_made_by(dataset),
    )


def retrieve_series(
    client: DICOMwebClient,
    study_uid: str,
    series_uid: str,
    expected_frame_of_reference_uid: str | None = None,
) -> DoseVolume:
    """Retrieve and validate exactly one usable RTDOSE instance.

    The CT FrameOfReferenceUID can be supplied to prevent overlaying
    a dose belonging to a different patient coordinate frame.
    """

    try:
        instances = client.retrieve_series(
            study_instance_uid=study_uid,
            series_instance_uid=series_uid,
        )
    except Exception as exc:
        raise DoseError(f"RTDOSE retrieval failed: {exc}") from exc

    if not instances:
        raise DoseError(
            f"RTDOSE series {series_uid} returned no instances."
        )

    usable = []
    errors = []

    for dataset in instances:
        try:
            frame_uid = _validate_frame_of_reference(
                dataset,
                expected_frame_of_reference_uid,
            )

            dose = _assemble(dataset)

            if dose.frame_of_reference_uid != frame_uid:
                raise DoseError("Inconsistent FrameOfReferenceUID.")

            if dose.study_uid != study_uid:
                raise DoseError("Retrieved dose belongs to another study.")

            if dose.series_uid != series_uid:
                raise DoseError("Retrieved dose belongs to another series.")

            usable.append(dose)

        except DoseError as exc:
            errors.append(str(exc))

    if len(usable) == 0 and len(errors) == 1:
        raise DoseError(errors[0])

    if len(usable) == 0:
        raise DoseError(
            "No usable PLAN RTDOSE instance found. "
            + "; ".join(errors)
        )

    if len(usable) != 1:
        raise DoseError(
            f"Expected exactly one usable RTDOSE instance, "
            f"found {len(usable)}."
        )

    return usable[0]


def load_dose(
    client: DICOMwebClient,
    study_uid: str,
    expected_frame_of_reference_uid: str | None = None,
) -> DoseVolume:
    """Find and retrieve exactly one usable PLAN RTDOSE for a study.

    This is the recommended entry point when the CT study is already
    loaded and its FrameOfReferenceUID is available.
    """

    series = search_for_series(client, study_uid)

    if not series:
        raise NoDose(
            f"No RTDOSE series found in study {study_uid}."
        )

    usable = []
    errors = []

    for result in series:
        series_uid = str(result.SeriesInstanceUID)

        try:
            dose = retrieve_series(
                client=client,
                study_uid=study_uid,
                series_uid=series_uid,
                expected_frame_of_reference_uid=(
                    expected_frame_of_reference_uid
                ),
            )
            usable.append(dose)

        except DoseError as exc:
            errors.append((series_uid, str(exc)))

    if len(usable) == 0 and len(errors) == 1:
        raise DoseError(errors[0][1])

    if len(usable) == 0:
        raise DoseError(
            "No usable RTDOSE found. "
            + "; ".join(f"{uid}: {why}" for uid, why in errors)
        )

    if len(usable) != 1:
        raise DoseError(
            f"Expected exactly one usable PLAN RTDOSE in study, "
            f"found {len(usable)}."
        )

    return usable[0]
