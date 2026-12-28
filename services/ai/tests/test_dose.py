"""Reading a plan's dose: hand-built RTDOSE files, no PACS."""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, RTDoseStorage

from app.dose import DoseError, NoDose, _assemble, load_dose, retrieve_series, search_for_series

STUDY = "1.2.3"
SERIES = "1.2.3.9"
FRAME = "1.2.3.7"
SCALING = 0.001


def make_dose(
    offsets=(0.0, 3.0, 6.0),
    z=-100.0,
    orientation=(1, 0, 0, 0, 1, 0),
    units="GY",
    summation="PLAN",
    frame=FRAME,
    series=SERIES,
) -> Dataset:
    """A 2 x 2 dose per slice. Slice k, as stored, holds k + 1 Gy everywhere."""
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = RTDoseStorage
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SOPClassUID = RTDoseStorage
    ds.SOPInstanceUID = series + ".1"
    ds.StudyInstanceUID = STUDY
    ds.SeriesInstanceUID = series
    ds.FrameOfReferenceUID = frame
    ds.Modality = "RTDOSE"
    ds.DoseUnits = units
    ds.DoseSummationType = summation
    ds.DoseGridScaling = SCALING
    ds.ImagePositionPatient = [10.0, 20.0, z]
    ds.ImageOrientationPatient = list(orientation)
    ds.PixelSpacing = [2.5, 2.5]
    ds.GridFrameOffsetVector = list(offsets)
    ds.NumberOfFrames = len(offsets)
    ds.Rows = ds.Columns = 2
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 32
    ds.HighBit = 31
    ds.PixelRepresentation = 0
    stored = np.stack([np.full((2, 2), (k + 1) / SCALING) for k in range(len(offsets))])
    ds.PixelData = stored.astype("<u4").tobytes()
    return ds


class FakeClient:
    """Answers like Orthanc's DICOMweb: searches in JSON, retrieves datasets."""

    def __init__(self, *doses: Dataset):
        self.doses = doses

    def search_for_series(self, study_instance_uid, search_filters):
        found = {d.SeriesInstanceUID for d in self.doses if d.StudyInstanceUID == study_instance_uid}
        return [{"00080060": {"vr": "CS", "Value": ["RTDOSE"]}, "0020000E": {"vr": "UI", "Value": [s]}} for s in found]

    def retrieve_series(self, study_instance_uid, series_instance_uid):
        return [d for d in self.doses if d.SeriesInstanceUID == series_instance_uid]


def test_as_eclipse_writes_it():
    dose = _assemble(make_dose())
    assert dose.shape == (3, 2, 2)
    assert dose.spacing == (3.0, 2.5, 2.5)
    assert dose.origin == (10.0, 20.0, -100.0)
    assert dose.gy[:, 0, 0] == pytest.approx([1, 2, 3])


def test_head_first_is_turned_over_and_starts_at_the_last_slice():
    # stored at -94, -97, -100: the first slice is the highest
    dose = _assemble(make_dose(offsets=(0.0, -3.0, -6.0), z=-94.0))
    assert dose.origin == (10.0, 20.0, -100.0)
    assert dose.spacing[0] == 3.0
    assert dose.gy[:, 0, 0] == pytest.approx([3, 2, 1])


def test_positions_instead_of_distances():
    dose = _assemble(make_dose(offsets=(-100.0, -97.0, -94.0)))
    assert dose.origin == (10.0, 20.0, -100.0)
    assert dose.gy[:, 0, 0] == pytest.approx([1, 2, 3])


def test_head_first_positions():
    dose = _assemble(make_dose(offsets=(-94.0, -97.0, -100.0), z=-94.0))
    assert dose.origin == (10.0, 20.0, -100.0)
    assert dose.gy[:, 0, 0] == pytest.approx([3, 2, 1])


def test_a_turned_scan():
    dose = _assemble(make_dose(orientation=(-1, 0, 0, 0, -1, 0)))
    assert dose.origin == (10.0, 20.0, -100.0)
    assert dose.gy[:, 0, 0] == pytest.approx([1, 2, 3])


@pytest.mark.parametrize(
    "change",
    [
        {"units": "RELATIVE"},
        {"summation": "BEAM"},
        {"offsets": (0.0,)},
        {"offsets": (0.0, 3.0, 7.0)},
        {"offsets": (0.0, 3.0, 3.0)},
    ],
)
def test_refused(change):
    with pytest.raises(DoseError):
        _assemble(make_dose(**change))


def test_search_reads_the_json_answer():
    found = search_for_series(FakeClient(make_dose()), STUDY)
    assert [str(s.SeriesInstanceUID) for s in found] == [SERIES]


def test_another_frame_of_reference_is_refused():
    with pytest.raises(DoseError, match="another scan"):
        retrieve_series(FakeClient(make_dose(frame="9.9")), STUDY, SERIES, FRAME)


def test_no_dose_is_not_an_error():
    with pytest.raises(NoDose):
        load_dose(FakeClient(), STUDY, FRAME)


def test_two_plans_are_never_picked_from():
    client = FakeClient(make_dose(), make_dose(series="1.2.3.10"))
    with pytest.raises(DoseError, match="exactly one"):
        load_dose(client, STUDY, FRAME)


def test_a_beam_next_to_the_plan_is_left_out():
    client = FakeClient(make_dose(), make_dose(series="1.2.3.10", summation="BEAM"))
    assert load_dose(client, STUDY, FRAME).series_uid == SERIES


class FakeCT:
    def __init__(self, frame):
        self.frame_of_reference_uid = frame


def call(monkeypatch, ct_frame, *doses):
    from fastapi.testclient import TestClient

    from app import main

    monkeypatch.setattr(main, "cached_load_series", lambda study, series: FakeCT(ct_frame))
    monkeypatch.setattr(main, "client", lambda: FakeClient(*doses))
    return TestClient(main.app).get("/dose", params={"study_uid": STUDY, "series_uid": "1.2.3.4"})


def test_the_endpoint_sends_gy_and_where_they_are(monkeypatch):
    response = call(monkeypatch, FRAME, make_dose(offsets=(0.0, -3.0, -6.0), z=-94.0))
    assert response.status_code == 200
    geometry = json.loads(response.headers["X-Geometry"])
    assert geometry == {
        "shape": [3, 2, 2],
        "spacing": [3.0, 2.5, 2.5],
        "origin": [10.0, 20.0, -100.0],
        "orientation": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    }
    gy = np.frombuffer(response.content, dtype="<f4").reshape(3, 2, 2)
    assert gy[:, 0, 0] == pytest.approx([3, 2, 1])


@pytest.mark.parametrize(
    "maker, model, made_by",
    [
        ("Varian Medical Systems", "Eclipse", "Varian Medical Systems Eclipse"),
        ("Βάριαν", None, "Βάριαν"),
        ("", "Eclipse", "Eclipse"),
        (None, None, ""),
    ],
)
def test_the_endpoint_says_which_program_made_it(monkeypatch, maker, model, made_by):
    dose = make_dose()
    dose.SpecificCharacterSet = "ISO_IR 192"
    if maker is not None:
        dose.Manufacturer = maker
    if model is not None:
        dose.ManufacturerModelName = model
    header = call(monkeypatch, FRAME, dose).headers["X-Dose-From"]
    assert header.isascii()
    assert json.loads(header) == made_by


def test_the_endpoint_without_a_dose(monkeypatch):
    assert call(monkeypatch, FRAME).status_code == 404


def test_the_endpoint_with_a_dose_from_another_scan(monkeypatch):
    response = call(monkeypatch, "9.9", make_dose())
    assert response.status_code == 422
    assert response.json()["detail"].startswith("The dose was planned on another scan")


def test_the_endpoint_when_the_scan_has_no_frame_of_reference(monkeypatch):
    assert call(monkeypatch, "", make_dose()).status_code == 422
