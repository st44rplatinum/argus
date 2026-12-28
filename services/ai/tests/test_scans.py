"""The scan list: slice thickness, contrast phase and the like of each scan."""

import pytest

from app import main


def entry(series_uid, description=None):
    item = {
        "0020000D": {"vr": "UI", "Value": ["1.1"]},
        "0020000E": {"vr": "UI", "Value": [series_uid]},
        "00080020": {"vr": "DA", "Value": ["20240110"]},
        "00100020": {"vr": "LO", "Value": ["ANON-1"]},
        "00201209": {"vr": "IS", "Value": [315]},
    }
    if description:
        item["0008103E"] = {"vr": "LO", "Value": [description]}
    return item


class Orthanc:
    def __init__(self, series, thickness):
        self.series, self.thickness, self.reads = series, thickness, 0

    def search_for_series(self, **_):
        return self.series

    def search_for_instances(self, study_uid, series_uid, limit=None):
        return [{"00080018": {"vr": "UI", "Value": [f"{series_uid}.1"]}}]

    def retrieve_instance_metadata(self, study_uid, series_uid, sop_uid):
        self.reads += 1
        if self.thickness[series_uid] == "broken":
            raise RuntimeError("no answer")
        value = self.thickness[series_uid]
        return {"00180050": {"vr": "DS", "Value": [value]}} if value else {}


@pytest.fixture
def scans(monkeypatch):
    def listed(orthanc):
        monkeypatch.setattr(main, "_client", orthanc)
        return {s["series_uid"]: s for s in main.scans()}

    main.slice_details.cache_clear()
    yield listed
    main.slice_details.cache_clear()


def test_each_scan_says_its_thickness_and_phase(scans):
    found = scans(Orthanc([entry("2.1", "portal venous"), entry("2.2")], {"2.1": 1.25, "2.2": None}))
    assert (found["2.1"]["thickness_mm"], found["2.1"]["phase"]) == (1.25, "portal venous")
    assert (found["2.2"]["thickness_mm"], found["2.2"]["phase"]) == (None, "")
    assert found["2.1"]["slices"] == 315


def test_each_scan_says_if_it_is_axial_and_its_kernel(scans):
    class Tagged(Orthanc):
        def retrieve_instance_metadata(self, study_uid, series_uid, sop_uid):
            return self.thickness[series_uid]

    axial = {"00200037": {"vr": "DS", "Value": [1, 0, 0, 0, 1, 0]}, "00181210": {"vr": "SH", "Value": ["Br40d", "3"]}}
    coronal = {"00200037": {"vr": "DS", "Value": [1, 0, 0, 0, 0, -1]}}
    found = scans(Tagged([entry("2.1"), entry("2.2"), entry("2.3")], {"2.1": axial, "2.2": coronal, "2.3": {}}))
    assert [found[uid]["axial"] for uid in ("2.1", "2.2", "2.3")] == [True, False, None]
    assert [found[uid]["kernel"] for uid in ("2.1", "2.2", "2.3")] == ["Br40d", "", ""]


def test_any_other_description_is_not_passed_on(scans):
    found = scans(Orthanc([entry("2.1", "Papadopoulos portal")], {"2.1": 5}))
    assert found["2.1"]["phase"] == ""
    assert "Papadopoulos" not in str(found)


def test_a_scan_that_cannot_be_read_is_still_listed(scans):
    found = scans(Orthanc([entry("2.1"), entry("2.2")], {"2.1": "broken", "2.2": 5}))
    assert found["2.1"]["thickness_mm"] is None
    assert found["2.2"]["thickness_mm"] == 5


def test_thickness_is_read_once(scans):
    orthanc = Orthanc([entry("2.1")], {"2.1": 2})
    scans(orthanc)
    scans(orthanc)
    assert orthanc.reads == 1
