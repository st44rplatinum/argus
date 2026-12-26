"""a lesion measured inside an outline drawn by hand"""
import json

import numpy as np
import pytest

from app.hand import fill, mean_hu, measure

SQUARE = [(1.5, 1.5), (1.5, 6.5), (5.5, 6.5), (5.5, 1.5)]

def circle(radius):
    turn = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    return np.column_stack([50 + radius * np.sin(turn), 50 + radius * np.cos(turn)])


def test_a_square_is_filled_whichever_way_it_was_drawn():
    for points in (SQUARE, SQUARE[::-1]):
        mask = fill(points, (10, 10))
        assert mask.sum() == 20 and mask[2:6, 2:7].all()


def test_a_notch_stays_empty():
    notch = [(0.5, 0.5), (0.5, 9.5), (9.5, 9.5), (9.5, 6.5), (3.5, 6.5), (3.5, 3.5), (9.5, 3.5), (9.5, 0.5)]
    mask = fill(notch, (12, 12))
    assert mask.sum() == 63 and not mask[6, 5]


def test_outside_the_image_is_left_out():
    assert fill([(-3.5, -3.5), (-3.5, 2.5), (2.5, 2.5), (2.5, -3.5)], (10, 10)).sum() == 9


def test_a_20_mm_circle():
    # drawn 1 mm too wide around a dark lesion, 0.5 mm pixels
    rows, columns = np.indices((100, 100))
    hu = np.where(np.hypot(rows - 50, columns - 50) <= 18, -10.0, 30.0)
    found = measure(circle(20), hu, (0.5, 0.5))
    assert found["long_axis_mm"] == pytest.approx(20, abs=1)
    assert found["short_axis_mm"] == pytest.approx(20, abs=1)
    assert found["mean_hu"] == pytest.approx(-10)
    json.dumps(found)


def test_a_small_one_still_has_an_average():
    mask = fill(circle(3), (100, 100))
    assert mean_hu(np.full((100, 100), 45.0), mask, (0.5, 0.5)) == pytest.approx(45)


def test_a_line_is_refused():
    with pytest.raises(ValueError):
        measure([(5, 5), (5, 9)], np.zeros((10, 10)), (1.0, 1.0))


def test_the_service_measures_a_drawing_on_its_slice(monkeypatch):
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from app import main

    array = np.zeros((3, 100, 100), np.float32)
    array[1] = 45.0
    volume = SimpleNamespace(array=array, shape=array.shape, spacing=(5.0, 0.5, 0.5))
    monkeypatch.setattr(main, "cached_load_series", lambda study_uid, series_uid: volume)

    def ask(points, on):
        request = {"study_uid": "1", "series_uid": "2", "slice": on, "points": points}
        return TestClient(main.app).post("/measure-hand", json=request)

    found = ask(circle(20).tolist(), 1).json()
    assert found["mean_hu"] == pytest.approx(45)
    assert found["outline"]["slice"] == 1 and len(found["outline"]["long_axis"]) == 2
    assert ask(circle(20).tolist(), 3).status_code == 422, "no such slice"
    assert ask([[5, 5], [5, 9]], 1).status_code == 422, "a line"


def test_track_goes_on_past_a_lesion_only_the_doctor_could_outline(monkeypatch):
    import SimpleITK as sitk

    from app.tasks import track

    # a dark lesion in liver, and air beside it, which can't be measured
    z, y, x = np.indices((40, 40, 60))
    array = np.where((z - 20) ** 2 + (y - 20) ** 2 + (x - 20) ** 2 <= 81, -10.0, 30.0).astype(np.float32)
    array[:, :, 48:] = -1000.0
    image = sitk.GetImageFromArray(array)
    monkeypatch.setattr("app.dicomweb.client_for", lambda url: None)
    monkeypatch.setattr("app.dicomweb.load_series", lambda client, study, series: image)
    monkeypatch.setattr("app.nifti.volume_to_sitk", lambda volume: volume)
    monkeypatch.setattr(track, "transform_for", lambda key, fixed, moving: sitk.TranslationTransform(3))
    request = {
        "dicomweb_url": "", "study_uid": "s2", "series_uid": "now", "study_date": "20250701",
        "points": [[20, 20, 20], [55, 20, 20]],
        "priors": [{"study_uid": "s1", "series_uid": "old", "date": "20240101", "registration_key": "key"}],
    }

    # not drawn, or only the other one is
    for by_hand in (None, [0]):
        with pytest.raises(ValueError, match="air or gas"):
            track.run({**request, "by_hand": by_hand}, lambda stage: None)

    result = track.run({**request, "by_hand": [1]}, lambda stage: None)
    json.dumps(result)
    followed, drawn = (lesion["measurements"] for lesion in result["lesions"])
    assert [(m["date"], m["seen"]) for m in followed] == [("20240101", True), ("20250701", True)]
    assert [(m["date"], m["seen"], m["unmeasured"]) for m in drawn] == [("20240101", False, True), ("20250701", False, True)]
    # where to open that scan to draw on it
    assert drawn[0]["point"] == pytest.approx([55, 20, 20])
