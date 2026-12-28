"""Anonymise CT images on their way into Argus.

Only what Argus needs is copied, so whatever else a file carries (names,
hospital, private tags, free text) never reaches Orthanc. Each patient gets a
pseudonym and one date shift, so the time between scans stays right, and a
scan imported later joins the same patient. The link is kept on this machine,
by a salted hash of the patient ID, never the ID itself.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import secrets
import sys
from copy import deepcopy
from pathlib import Path

from pydicom.dataset import Dataset, FileMetaDataset

from .phase import contrast_phase

CT_IMAGE = "1.2.840.10008.5.1.4.1.1.2"

# the image, where it lies in the patient, and how to read it as HU
KEEP = (
    "SOPClassUID",
    "Modality",
    "ImageType",
    "PatientPosition",
    "SeriesNumber",
    "InstanceNumber",
    "AcquisitionNumber",
    "ImagePositionPatient",
    "ImageOrientationPatient",
    "PixelSpacing",
    "SliceThickness",
    "SpacingBetweenSlices",
    "KVP",
    "ConvolutionKernel",
    "SamplesPerPixel",
    "PhotometricInterpretation",
    "Rows",
    "Columns",
    "BitsAllocated",
    "BitsStored",
    "HighBit",
    "PixelRepresentation",
    "PixelPaddingValue",
    "RescaleIntercept",
    "RescaleSlope",
    "RescaleType",
    "WindowCenter",
    "WindowWidth",
    "PixelData",
)
DATES = ("StudyDate", "SeriesDate", "AcquisitionDate", "ContentDate")
UIDS = ("StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "FrameOfReferenceUID")
# required to be present, so present and empty
EMPTY = ("PatientBirthDate", "PatientSex", "StudyTime", "ReferringPhysicianName", "StudyID", "AccessionNumber")


def links_path() -> Path:
    if sys.platform == "darwin":
        data = Path.home() / "Library" / "Application Support"
    else:
        data = Path(os.environ.get("LOCALAPPDATA", Path.home()))
    return data / "Argus" / "import-links.json"


class Links:
    """Each patient's pseudonym and date shift, found by a salted hash of who they are."""

    def __init__(self, path: Path):
        self.path = Path(path)
        if self.path.is_file():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            saved = {"salt": secrets.token_hex(16), "patients": {}}
        self.salt = bytes.fromhex(saved["salt"])
        self.patients = saved["patients"]

    def _hash(self, text: str) -> str:
        return hashlib.sha256(self.salt + text.encode("utf-8")).hexdigest()

    def patient(self, who: str) -> tuple[str, int, bool]:
        """Pseudonym, date shift in days, and whether this patient is new."""
        key = self._hash(who)
        if key in self.patients:
            known = self.patients[key]
            return known["pseudonym"], known["shift_days"], False
        taken = {p["pseudonym"] for p in self.patients.values()}
        pseudonym = f"ANON-{secrets.token_hex(3).upper()}"
        while pseudonym in taken:
            pseudonym = f"ANON-{secrets.token_hex(3).upper()}"
        # back by one to ten years, the same for all of this patient's scans
        shift = -(365 + secrets.randbelow(9 * 365))
        self.patients[key] = {"pseudonym": pseudonym, "shift_days": shift}
        return pseudonym, shift, True

    def uid(self, old: str) -> str:
        """A new UID for an old one, the same every time on this machine."""
        digest = hashlib.sha256(self.salt + b"uid:" + old.encode("ascii")).digest()
        return f"2.25.{int.from_bytes(digest[:16], 'big')}"

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_suffix(".partial")
        partial.write_text(json.dumps({"salt": self.salt.hex(), "patients": self.patients}), encoding="utf-8")
        os.replace(partial, self.path)


def who(dataset: Dataset) -> str:
    """What says which patient this is: the ID, else the name and birth date."""
    patient_id = str(dataset.get("PatientID", "")).strip()
    if patient_id:
        return f"id:{patient_id}"
    name = str(dataset.get("PatientName", "")).strip()
    born = str(dataset.get("PatientBirthDate", "")).strip()
    if name or born:
        return f"name:{name}|{born}"
    # nothing to go on: this study is a patient of its own
    return f"study:{dataset.StudyInstanceUID}"


def shift_date(value: str, days: int) -> str | None:
    try:
        date = datetime.datetime.strptime(str(value).strip()[:8], "%Y%m%d").date()
    except ValueError:
        return None
    return (date + datetime.timedelta(days=days)).strftime("%Y%m%d")


def anonymise(source: Dataset, pseudonym: str, shift_days: int, links: Links) -> Dataset:
    """A new dataset with only the kept tags, the pseudonym, shifted dates and new UIDs."""
    out = Dataset()
    for keyword in KEEP:
        if keyword in source:
            out[keyword] = deepcopy(source[keyword])
    for keyword in DATES:
        shifted = shift_date(source.get(keyword, ""), shift_days)
        if shifted:
            setattr(out, keyword, shifted)
    for keyword in UIDS:
        if keyword in source:
            setattr(out, keyword, links.uid(str(source[keyword].value)))
    out.PatientName = pseudonym
    out.PatientID = pseudonym
    for keyword in EMPTY:
        setattr(out, keyword, "")
    # the description itself can hold a name, so only the phase read from it is kept
    phase = contrast_phase(source)
    if phase:
        out.SeriesDescription = phase
    out.PatientIdentityRemoved = "YES"
    out.DeidentificationMethod = "Argus: image and geometry kept, dates shifted, new UIDs"
    out.LongitudinalTemporalInformationModified = "MODIFIED"

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = out.SOPClassUID
    meta.MediaStorageSOPInstanceUID = out.SOPInstanceUID
    meta.TransferSyntaxUID = source.file_meta.TransferSyntaxUID
    out.file_meta = meta
    # without it the file is written with no DICM prefix, and nothing reads it back
    out.preamble = b"\0" * 128
    return out
