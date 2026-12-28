"""Lesions marked on an earlier scan are found again on the current one."""

from __future__ import annotations

import json

import numpy as np
import pytest
import SimpleITK as sitk

from app.tasks import place


def liver(middle, radius=9, hu=-10.0):
    """Liver at 30 HU with one lesion, `middle` as (x, y, z), 1 mm voxels."""
    z, y, x = np.indices((70, 70, 70))
    ball = (x - middle[0]) ** 2 + (y - middle[1]) ** 2 + (z - middle[2]) ** 2 <= radius**2
    return sitk.GetImageFromArray(np.where(ball, hu, 30.0).astype(np.float32))


def test_where_now_undoes_a_move_and_a_bend():
    rigid = sitk.Euler3DTransform((35.0, 35.0, 35.0), 0.1, -0.05, 0.08, (300.0, -40.0, -600.0))
    bend = sitk.BSplineTransformInitializer(liver((35, 35, 35)), [3, 3, 3], order=3)
    bend.SetParameters(np.random.default_rng(0).uniform(-4, 4, len(bend.GetParameters())).tolist())
    both = sitk.CompositeTransform(3)
    both.AddTransform(rigid)
    both.AddTransform(bend)

    for point in ((35.0, 35.0, 35.0), (15.0, 50.0, 25.0), (55.0, 20.0, 48.0)):
        assert place.where_now(both, both.TransformPoint(point)) == pytest.approx(point, abs=0.1)


def run(monkeypatch, current, earlier, transform, points):
    """The job, with these images as the two scans and this as their registration."""
    monkeypatch.setattr("app.dicomweb.client_for", lambda url: None)
    monkeypatch.setattr("app.dicomweb.load_series", lambda client, study, series: {"cur": current, "old": earlier}[series])
    monkeypatch.setattr("app.nifti.volume_to_sitk", lambda volume: volume)
    monkeypatch.setattr(place, "transform_for", lambda key, fixed, moving, progress: transform)
    request = {
        "dicomweb_url": "", "study_uid": "s2", "series_uid": "cur", "prior_study_uid": "s1",
        "prior_series_uid": "old", "registration_key": "key", "points": points,
    }
    result = place.run(request, lambda stage: None)
    json.dumps(result)
    return result["places"]


def test_a_lesion_is_found_where_it_is_now(monkeypatch):
    # it moved 12 mm, and the registration is 4 mm short of that
    earlier, current = liver((25, 35, 35)), liver((37, 35, 35), radius=7)
    transform = sitk.TranslationTransform(3, (-8.0, 0.0, 0.0))
    [found] = run(monkeypatch, current, earlier, transform, [[25.0, 35.0, 35.0]])
    assert found["found"] is True
    # its middle, not where the registration left it
    assert found["point"] == pytest.approx([37, 35, 35], abs=2)


@pytest.mark.parametrize("hu", [30.0, 70.0])
def test_a_lesion_that_is_gone_is_not_found(monkeypatch, hu):
    # nothing there now, or something brighter than liver instead of darker
    earlier, current = liver((25, 35, 35)), liver((25, 35, 35), hu=hu)
    [gone] = run(monkeypatch, current, earlier, sitk.TranslationTransform(3), [[25.0, 35.0, 35.0]])
    assert gone["found"] is False
    assert gone["point"] == pytest.approx([25, 35, 35], abs=0.1)


def test_a_lesion_outside_the_new_scan_is_not_found(monkeypatch):
    image = liver((25, 35, 35))
    transform = sitk.TranslationTransform(3, (0.0, 0.0, 200.0))
    [outside] = run(monkeypatch, image, image, transform, [[25.0, 35.0, 35.0]])
    assert outside["found"] is False
