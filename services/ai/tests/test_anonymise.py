"""Import and anonymisation, on made-up files that carry everything a real one might."""

from __future__ import annotations

import datetime
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from pydicom import dcmread, dcmwrite
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from app import anonymise as module
from app.anonymise import Links, anonymise, who
from app.tasks import import_scans

# what must never come out the other side
NAME = "Papadopoulos^Maria"
PATIENT_ID = "HOSP-778812"
SECRETS = ("Papadopoulos", "Maria", "778812", "General Hospital", "Dr Smith", "19580214", "Kifisias", "liver mets?")


def ct_slice(z, *, patient_id=PATIENT_ID, study_date="20240110", study=None, series=None, frame=None, sop=CTImageStorage, image_type=("ORIGINAL", "PRIMARY", "AXIAL")):
    ds = Dataset()
    ds.SOPClassUID = sop
    ds.SOPInstanceUID = generate_uid()
    ds.StudyInstanceUID = study or generate_uid()
    ds.SeriesInstanceUID = series or generate_uid()
    ds.FrameOfReferenceUID = frame or generate_uid()
    ds.Modality = "CT"
    ds.ImageType = list(image_type)
    ds.PatientName = NAME
    ds.PatientID = patient_id
    ds.PatientBirthDate = "19580214"
    ds.PatientSex = "F"
    ds.PatientAddress = "Kifisias 12, Athens"
    ds.InstitutionName = "General Hospital"
    ds.ReferringPhysicianName = "Dr Smith"
    ds.StudyDescription = "CT abdomen Papadopoulos liver mets?"
    ds.SeriesDescription = "Papadopoulos ABD PORTAL VENOUS 2.0"
    ds.ContrastBolusAgent = "Papadopoulos 100 ml"
    ds.StudyDate = study_date
    ds.SeriesDate = study_date
    ds.StudyTime = "101500"
    ds.AccessionNumber = "778812-01"
    ds.add_new(0x00191010, "LO", "Papadopoulos private")
    ds.InstanceNumber = int(z)
    ds.ImagePositionPatient = [0.0, 0.0, float(z)]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.PixelSpacing = [0.7, 0.7]
    ds.SliceThickness = 2.0
    ds.RescaleIntercept = -1024
    ds.RescaleSlope = 1
    ds.Rows = ds.Columns = 4
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = (np.arange(16, dtype=np.uint16) + int(z)).tobytes()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = sop
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    return ds


def scan(folder: Path, study_date: str, slices=3, **kw) -> list[Dataset]:
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    folder.mkdir(parents=True, exist_ok=True)
    made = []
    for z in range(slices):
        ds = ct_slice(z, study_date=study_date, study=study, series=series, frame=frame, **kw)
        dcmwrite(folder / f"{study_date}-{z}.dcm", ds, enforce_file_format=True)
        made.append(ds)
    return made


def as_bytes(ds: Dataset) -> bytes:
    out = BytesIO()
    dcmwrite(out, ds, enforce_file_format=True)
    return out.getvalue()


class Orthanc:
    """Keeps what would have been stored, written as dicomweb-client writes it."""

    def __init__(self):
        self.stored = []

    def store_instances(self, datasets):
        for d in datasets:
            out = BytesIO()
            dcmwrite(out, d)
            self.stored.append(dcmread(BytesIO(out.getvalue())))
        return Dataset()


def days(a: str, b: str) -> int:
    parse = lambda d: datetime.datetime.strptime(d, "%Y%m%d").date()
    return (parse(b) - parse(a)).days


def test_nothing_that_names_the_patient_is_kept(tmp_path):
    source = ct_slice(0)
    links = Links(tmp_path / "links.json")
    pseudonym, shift, _ = links.patient(who(source))
    out = anonymise(source, pseudonym, shift, links)

    written = as_bytes(out)
    for secret in SECRETS:
        assert secret.encode() not in written, secret
    assert out.PatientID == out.PatientName == pseudonym
    assert out.PatientIdentityRemoved == "YES"
    assert out.SeriesDescription == "portal venous", "only the phase, never the text around it"
    assert all(t.group % 2 == 0 for t in out.keys()), "a private tag was kept"


def test_the_image_and_where_it_lies_are_kept(tmp_path):
    source = ct_slice(7)
    links = Links(tmp_path / "links.json")
    out = anonymise(source, "ANON-1", -400, links)
    assert out.PixelData == source.PixelData
    for keyword in ("ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing", "RescaleIntercept", "Rows"):
        assert out[keyword].value == source[keyword].value
    for keyword in ("StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "FrameOfReferenceUID"):
        assert out[keyword].value != source[keyword].value
        assert out[keyword].value == links.uid(source[keyword].value), "the same UID maps the same way"


def test_a_patient_keeps_one_pseudonym_and_one_shift(tmp_path):
    path = tmp_path / "links.json"
    links = Links(path)
    first = links.patient(f"id:{PATIENT_ID}")
    assert first[2] is True and 365 <= -first[1] <= 10 * 365
    links.save()

    again = Links(path).patient(f"id:{PATIENT_ID}")
    assert again[:2] == first[:2] and again[2] is False
    other = Links(path).patient("id:SOMEONE-ELSE")
    assert other[0] != first[0]

    saved = path.read_text()
    assert PATIENT_ID not in saved and "778812" not in saved


def test_scans_months_apart_stay_months_apart(tmp_path):
    scan(tmp_path / "in" / "jan", "20240110")
    scan(tmp_path / "in" / "jul", "20240710")
    orthanc = Orthanc()
    result = run(tmp_path, tmp_path / "in", orthanc)

    assert len(result["patients"]) == 1
    assert result["patients"][0]["series"] == 2
    dates = sorted({d.StudyDate for d in orthanc.stored})
    assert len(dates) == 2 and days(*dates) == days("20240110", "20240710")
    assert dates != ["20240110", "20240710"]
    assert {d.SeriesDate for d in orthanc.stored} == set(dates)


def test_a_follow_up_imported_later_joins_the_patient(tmp_path):
    scan(tmp_path / "first", "20240110")
    scan(tmp_path / "later", "20241002")
    scan(tmp_path / "someone-else", "20240501", patient_id="HOSP-1")
    orthanc = Orthanc()
    first = run(tmp_path, tmp_path / "first", orthanc)
    later = run(tmp_path, tmp_path / "later", orthanc)
    other = run(tmp_path, tmp_path / "someone-else", orthanc)

    assert first["patients"][0]["new"] and not later["patients"][0]["new"]
    assert later["patients"][0]["pseudonym"] == first["patients"][0]["pseudonym"]
    assert other["patients"][0]["pseudonym"] != first["patients"][0]["pseudonym"]
    mine = sorted({d.StudyDate for d in orthanc.stored if d.PatientID == first["patients"][0]["pseudonym"]})
    assert days(*mine) == days("20240110", "20241002")


def test_importing_the_same_folder_twice_gives_the_same_images(tmp_path):
    scan(tmp_path / "in", "20240110")
    orthanc = Orthanc()
    run(tmp_path, tmp_path / "in", orthanc)
    run(tmp_path, tmp_path / "in", orthanc)
    uids = [d.SOPInstanceUID for d in orthanc.stored]
    assert len(set(uids)) == 3 and len(uids) == 6, "Orthanc keeps one copy of each"


def test_what_is_not_a_ct_slice_is_left_behind(tmp_path):
    folder = tmp_path / "in"
    scan(folder, "20240110", slices=2)
    dcmwrite(folder / "scout.dcm", ct_slice(0, image_type=("ORIGINAL", "PRIMARY", "LOCALIZER")), enforce_file_format=True)
    dcmwrite(folder / "dose.dcm", ct_slice(0, sop=SecondaryCaptureImageStorage), enforce_file_format=True)
    screen = ct_slice(0, image_type=("DERIVED", "SECONDARY", "SCREEN SAVE"))
    dcmwrite(folder / "screen.dcm", screen, enforce_file_format=True)
    colour = ct_slice(0)
    colour.PhotometricInterpretation = "RGB"
    dcmwrite(folder / "colour.dcm", colour, enforce_file_format=True)
    (folder / "notes.txt").write_text("not an image")

    orthanc = Orthanc()
    result = run(tmp_path, folder, orthanc)
    assert result["files"] == 7
    assert result["patients"][0]["images"] == 2
    assert result["skipped"] == {"scout": 1, "not a CT slice": 1, "screen capture": 2, "not DICOM": 1}
    assert len(orthanc.stored) == 2


def test_an_empty_folder_imports_nothing(tmp_path):
    (tmp_path / "in").mkdir()
    result = run(tmp_path, tmp_path / "in", Orthanc())
    assert result == {"files": 0, "patients": [], "skipped": {}}
    assert not (tmp_path / "links.json").exists()


def run(tmp_path, folder, orthanc):
    request = {"folder": str(folder), "links": str(tmp_path / "links.json"), "dicomweb_url": "unused"}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("app.dicomweb.client_for", lambda url: orthanc)
        return import_scans.run(request, lambda stage: None)


def test_the_folder_is_never_written_down(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from app import db, jobs, main

    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "jobs.sqlite3"))
    monkeypatch.setattr(jobs, "job_queue", __import__("queue").Queue())
    db.init_db()
    folder = tmp_path / "Papadopoulos Maria CT"
    folder.mkdir()

    job = TestClient(main.app).post("/import", json={"folder": str(folder)}).json()
    assert jobs.unsaved[job["id"]] == {"folder": str(folder)}
    assert b"Papadopoulos" not in (tmp_path / "jobs.sqlite3").read_bytes()
    jobs.unsaved.pop(job["id"])


def test_a_missing_folder_is_refused(tmp_path):
    from fastapi.testclient import TestClient

    from app import main

    response = TestClient(main.app).post("/import", json={"folder": str(tmp_path / "nowhere")})
    assert response.status_code == 422


def test_the_links_are_kept_where_each_system_keeps_app_data(tmp_path, monkeypatch):
    monkeypatch.setattr(module.Path, "home", lambda: tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))

    monkeypatch.setattr(module.sys, "platform", "win32")
    assert module.links_path() == tmp_path / "local" / "Argus" / "import-links.json"
    monkeypatch.setattr(module.sys, "platform", "darwin")
    assert module.links_path() == tmp_path / "Library" / "Application Support" / "Argus" / "import-links.json"
