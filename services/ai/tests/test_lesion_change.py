"""Lesion measurement: right volume sharp or blurred, and air refused."""

from __future__ import annotations

import json
import numpy as np
import pytest
import SimpleITK as sitk

from app.tasks.lesion_change import measure_lesion


def liver_with_lesion(blur_mm=0.0):
    """Liver at 30 HU with a 9 mm radius sphere at -10 HU, 1 mm voxels."""
    z, y, x = np.indices((40, 40, 40))
    sphere = (z - 20) ** 2 + (y - 20) ** 2 + (x - 20) ** 2 <= 81
    image = sitk.GetImageFromArray(np.where(sphere, -10.0, 30.0).astype(np.float32))
    if blur_mm:
        image = sitk.DiscreteGaussian(image, variance=blur_mm**2)
    return image, float(sphere.sum())


@pytest.mark.parametrize("blur_mm", [0.0, 1.0])
def test_half_way_threshold_keeps_the_volume(blur_mm):
    # a blurred edge counts half in, half out; the curve still costs a
    # little (the radius shrinks by about blur^2 / radius), so small lesions
    # under heavy blur read small
    image, truth = liver_with_lesion(blur_mm)
    measured = measure_lesion(image, (20.0, 20.0, 20.0))
    assert measured["volume_mm3"] == pytest.approx(truth, rel=0.08)


def test_air_is_refused():
    image = sitk.GetImageFromArray(np.full((20, 20, 20), -950.0, np.float32))
    with pytest.raises(ValueError, match="air or gas"):
        measure_lesion(image, (10.0, 10.0, 10.0))


def test_a_seed_near_the_edge_still_measures_the_whole_lesion():
    # 7 mm off the centre of a 9 mm lesion: the seed steps inward first
    image, truth = liver_with_lesion(1.0)
    measured = measure_lesion(image, (27.0, 20.0, 20.0))
    assert measured["volume_mm3"] == pytest.approx(truth, rel=0.08)


def test_the_average_hu_leaves_out_the_blurred_rim():
    from app.tasks.track import _measure, _row

    # with the rim it would read about -6
    row = _row("20240101", _measure(liver_with_lesion(1.0)[0], (20.0, 20.0, 20.0)))
    assert row["mean_hu"] == pytest.approx(-10, abs=1)
    json.dumps(row)


def test_a_small_lesion_still_has_an_average_hu():
    # 6 mm across, so the outer 2 mm are nearly all of it
    z, y, x = np.indices((40, 40, 40))
    small = (z - 20) ** 2 + (y - 20) ** 2 + (x - 20) ** 2 <= 9
    image = sitk.GetImageFromArray(np.where(small, -10.0, 30.0).astype(np.float32))
    assert measure_lesion(image, (20.0, 20.0, 20.0))["mean_hu"] == pytest.approx(-10, abs=1)


def test_the_average_hu_leaves_out_half_filled_end_slices():
    # 5 mm slices: the lesion ends inside the first and the last one it is on
    y, x = np.indices((60, 60))
    disc = (y - 30) ** 2 + (x - 30) ** 2 <= 100
    array = np.full((13, 60, 60), 30.0, np.float32)
    array[4:9, disc] = -10.0
    array[[4, 8]] = np.where(disc, 5.0, 30.0)
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((1.0, 1.0, 5.0))
    measured = measure_lesion(image, (30.0, 30.0, 30.0))
    # all five slices are in its size
    assert measured["volume_mm3"] == pytest.approx(disc.sum() * 25, rel=0.2)
    assert measured["mean_hu"] == pytest.approx(-10, abs=0.5)


def scene():
    """Liver at 30 HU with a dark lesion (-10), a bright one (70) and a block of fat (-100)."""
    z, y, x = np.indices((40, 80, 80))
    ball = lambda cy, cx: (z - 20) ** 2 + (y - cy) ** 2 + (x - cx) ** 2 <= 49
    array = np.full((40, 80, 80), 30.0, np.float32)
    array[ball(20, 20)] = -10.0
    array[ball(20, 55)] = 70.0
    array[:, 60:, :] = -100.0
    return sitk.GetImageFromArray(array)


def test_tracking_accepts_the_same_kind_of_lesion():
    from app.tasks.lesion_change import measure_lesion

    measured = measure_lesion(scene(), (20.0, 20.0, 20.0), like=-40.0)
    assert measured["contrast_hu"] == pytest.approx(-40, abs=3)


@pytest.mark.parametrize(
    "point, why",
    [
        ((38.0, 38.0, 20.0), "plain liver"),
        ((55.0, 20.0, 20.0), "a bright lesion when tracking a dark one"),
        ((40.0, 57.0, 20.0), "fat next to the liver"),
    ],
)
def test_tracking_refuses_what_is_not_the_lesion(point, why):
    from app.tasks.lesion_change import NotSeen, measure_lesion

    with pytest.raises(NotSeen):
        measure_lesion(scene(), point, like=-40.0)


def test_a_grainy_scan_does_not_measure_as_empty():
    # noise half the contrast: raw voxels missed their own threshold here
    image, truth = liver_with_lesion(0.0)
    noise = np.random.default_rng(0).normal(0, 20, sitk.GetArrayFromImage(image).shape).astype(np.float32)
    grainy = sitk.GetImageFromArray(sitk.GetArrayFromImage(image) + noise)
    for seed in ((20.0, 20.0, 20.0), (22.0, 19.0, 20.0), (18.0, 21.0, 22.0)):
        assert measure_lesion(grainy, seed)["volume_mm3"] == pytest.approx(truth, rel=0.3)


def test_outline_is_in_the_whole_scans_voxels():
    # radius 12 starts the box at 8, so a missing offset shows
    image, _ = liver_with_lesion(1.0)
    outline = measure_lesion(image, (20.0, 20.0, 20.0), radius_mm=12)["outline"]

    assert outline["slice"] in (19, 20, 21)
    edge = np.asarray(outline["edge"])
    assert len(edge) > 0
    distances = np.hypot(edge[:, 0] - 20, edge[:, 1] - 20)
    assert np.all((distances >= 7) & (distances <= 10))
    (r1, c1), (r2, c2) = outline["long_axis"]
    assert 16 <= np.hypot(r1 - r2, c1 - c2) <= 19
    # numpy integers don't go through JSON
    json.dumps(outline)


EVEN = lambda mm: [float(mm)] * 6


def test_margins_grow_the_outline_by_their_width():
    image, _ = liver_with_lesion(0.0)
    contours = measure_lesion(image, (20.0, 20.0, 20.0), margins_mm=[EVEN(5)])["contours"]

    middle = {c["ring"]: np.asarray(c["edge"]) for c in contours if c["slice"] == 20}
    for ring, (low, high) in {"GTV": (8, 9.5), "CTV": (13, 14.5)}.items():
        distances = np.hypot(middle[ring][:, 0] - 20, middle[ring][:, 1] - 20)
        assert np.all((distances >= low) & (distances <= high)), ring
    # grown in 3D, so it reaches slices the lesion doesn't
    assert min(slices(contours, "CTV")) == min(slices(contours, "GTV")) - 5
    json.dumps(contours)


def test_no_margins_still_outlines_every_slice():
    image, _ = liver_with_lesion(0.0)
    measured = measure_lesion(image, (20.0, 20.0, 20.0), margins_mm=())

    assert {c["ring"] for c in measured["contours"]} == {"GTV"}
    # a sphere of radius 9 around slice 20
    assert slices(measured["contours"], "GTV") == set(range(12, 29))
    assert "contours" not in measure_lesion(image, (20.0, 20.0, 20.0))


def slices(contours, ring):
    return {c["slice"] for c in contours if c["ring"] == ring}


CENTRE = (30, 35, 35)


def lesion_scan(orientation=(1, 0, 0, 0, 1, 0)):
    """A 9 mm lesion at slice 30, row 35, column 35 of a 60 x 70 x 70 scan, 1 mm voxels."""
    from types import SimpleNamespace

    from app.nifti import volume_to_sitk

    z, y, x = np.indices((60, 70, 70))
    ball = (z - 30) ** 2 + (y - 35) ** 2 + (x - 35) ** 2 <= 81
    volume = SimpleNamespace(array=np.where(ball, -10.0, 30.0).astype(np.float32), shape=ball.shape,
                             spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0), orientation=orientation)
    return volume_to_sitk(volume)


def rings_of(image, margins_mm):
    point = image.TransformIndexToPhysicalPoint(CENTRE[::-1])
    contours = measure_lesion(image, point, margins_mm=margins_mm)["contours"]
    json.dumps(contours)
    return contours, np.asarray(point)


def test_six_equal_margins_are_a_plain_distance():
    from scipy.ndimage import distance_transform_edt

    from app.tasks.lesion_change import _grow

    spacing = (2.0, 0.8, 0.8)
    z, y, x = np.indices((40, 80, 80))
    ball = ((z - 20) * 2.0) ** 2 + ((y - 40) * 0.8) ** 2 + ((x - 40) * 0.8) ** 2 <= 81
    grown = _grow(ball, spacing, [(10.0, 10.0)] * 3)
    assert np.array_equal(grown, distance_transform_edt(~ball, sampling=spacing) <= 10)


# on a flipped scan a higher column is further right and a higher row further front
@pytest.mark.parametrize("orientation", [(1, 0, 0, 0, 1, 0), (-1, 0, 0, 0, -1, 0)])
def test_a_smaller_back_margin_lands_at_the_back(orientation):
    image = lesion_scan(orientation)
    contours, centre = rings_of(image, [EVEN(0), [10, 10, 10, 6, 10, 10]])

    edge = next(c["edge"] for c in contours if c["ring"] == "PTV" and c["slice"] == 30)
    away = np.array([image.TransformIndexToPhysicalPoint((column, row, 30)) for row, column in edge]) - centre
    # patient axes: +x left, +y back. The lesion itself reaches 8 here
    assert away[:, 0].max() == pytest.approx(18) and away[:, 0].min() == pytest.approx(-18)
    assert away[:, 1].max() == pytest.approx(14), "back"
    assert away[:, 1].min() == pytest.approx(-18), "front"
    assert not slices(contours, "CTV")


@pytest.mark.parametrize("orientation, head_is_up", [((1, 0, 0, 0, 1, 0), True), ((1, 0, 0, 0, -1, 0), False)])
def test_a_head_only_margin_grows_towards_the_head(orientation, head_is_up):
    contours, _ = rings_of(lesion_scan(orientation), [[0, 0, 0, 0, 10, 0]])
    assert slices(contours, "GTV") == set(range(22, 39))
    assert slices(contours, "CTV") == set(range(22, 49) if head_is_up else range(12, 39))


def test_each_side_goes_its_own_way():
    image = lesion_scan()
    contours, centre = rings_of(image, [[2, 4, 6, 8, 10, 12]])
    edge = next(c["edge"] for c in contours if c["ring"] == "CTV" and c["slice"] == 30)
    away = np.array([image.TransformIndexToPhysicalPoint((column, row, 30)) for row, column in edge]) - centre
    right, left, front, back = -away[:, 0].min(), away[:, 0].max(), -away[:, 1].min(), away[:, 1].max()
    assert (right, left, front, back) == pytest.approx((10, 12, 14, 16))
    assert (min(slices(contours, "CTV")), max(slices(contours, "CTV"))) == (22 - 12, 38 + 10)


def test_the_ptv_grows_from_the_ctv():
    contours, _ = rings_of(lesion_scan(), [EVEN(5), [5, 5, 5, 5, 10, 10]])
    reach = {ring: (min(slices(contours, ring)), max(slices(contours, ring))) for ring in ("GTV", "CTV", "PTV")}
    assert reach == {"GTV": (22, 38), "CTV": (17, 43), "PTV": (7, 53)}


def test_a_tilted_scan_takes_equal_margins_only():
    image = lesion_scan()
    image.SetDirection((0.8, 0.6, 0, -0.6, 0.8, 0, 0, 0, 1))
    contours, _ = rings_of(image, [EVEN(5)])
    assert slices(contours, "CTV") == set(range(17, 44))
    with pytest.raises(ValueError, match="tilted"):
        rings_of(image, [[5, 5, 5, 4, 5, 5]])


@pytest.mark.parametrize("margins", [[[10, 10]], [10, 10], [[31] * 6], [[-1] * 6], [[1] * 6] * 3])
def test_bad_margins_are_refused_before_any_loading(margins):
    from fastapi.testclient import TestClient

    from app.main import app

    request = {"study_uid": "1", "series_uid": "1", "point": [0, 0, 0], "margins_mm": margins}
    assert TestClient(app).post("/measure", json=request).status_code == 422


def spread_of(image):
    from app.tasks.lesion_change import spread

    measured = measure_lesion(image, (20.0, 20.0, 20.0))
    result = spread(image, (20.0, 20.0, 20.0), measured["long_axis_mm"])
    json.dumps(result)
    assert result["low_mm"] <= measured["long_axis_mm"] <= result["high_mm"]
    return result


def test_a_sharp_lesion_spreads_little():
    result = spread_of(liver_with_lesion(0.0)[0])
    assert result["measured"] == result["tries"] == 9
    assert result["high_mm"] - result["low_mm"] < 1


def test_a_fuzzier_edge_spreads_wider():
    width = lambda r: r["high_mm"] - r["low_mm"]
    assert width(spread_of(liver_with_lesion(2.0)[0])) > width(spread_of(liver_with_lesion(0.0)[0]))


def test_a_grainy_lesion_spreads_a_little_more():
    image, _ = liver_with_lesion(0.0)
    noise = np.random.default_rng(0).normal(0, 20, sitk.GetArrayFromImage(image).shape).astype(np.float32)
    result = spread_of(sitk.GetImageFromArray(sitk.GetArrayFromImage(image) + noise))
    assert result["high_mm"] - result["low_mm"] < 3


def test_a_cropped_box_measures_as_the_whole_scan():
    from types import SimpleNamespace

    from app.nifti import crop_to_sitk, volume_to_sitk
    from app.tasks.lesion_change import shift

    z, y, x = np.indices((30, 90, 80))
    array = np.where((z - 12) ** 2 * 4 + (y - 50) ** 2 * 0.64 + (x - 30) ** 2 * 0.64 <= 64, -10.0, 30.0)
    volume = SimpleNamespace(
        array=array.astype(np.float32), shape=array.shape, spacing=(2.0, 0.8, 0.8),
        origin=(-100.0, 50.0, 30.0), orientation=(1, 0, 0, 0, 1, 0),
    )
    whole = volume_to_sitk(volume)
    point = whole.TransformIndexToPhysicalPoint((30, 50, 12))

    expected = measure_lesion(whole, point, margins_mm=[[10, 10, 10, 6, 10, 10]])
    image, offset = crop_to_sitk(volume, point, 33.0)
    assert image.GetSize() != whole.GetSize()
    got = shift(measure_lesion(image, point, margins_mm=[[10, 10, 10, 6, 10, 10]]), offset)

    assert got["volume_mm3"] == pytest.approx(expected["volume_mm3"])
    assert got["outline"] == expected["outline"]
    assert got["contours"] == expected["contours"]


MIDDLE = (70.0, 70.0, 70.0)


def ball(across, size=140):
    """Where a ball this many mm across is, in the middle of a cube of 1 mm voxels."""
    z, y, x = (axis - size // 2 for axis in np.ogrid[:size, :size, :size])
    return z**2 + y**2 + x**2 <= (across / 2) ** 2


def big_lesion(across, noise_hu=0.0):
    """Liver at 30 HU with a dark lesion (-10) in the middle."""
    noise = np.random.default_rng(0).normal(0, noise_hu, (140, 140, 140)) if noise_hu else 0.0
    return sitk.GetImageFromArray((np.where(ball(across), -10.0, 30.0) + noise).astype(np.float32))


@pytest.mark.parametrize("across, noise_hu, off_mm", [(45, 0, 0), (60, 0, 0), (50, 20, 0), (50, 20, 15), (110, 20, 0)])
def test_a_lesion_too_big_for_the_usual_box(across, noise_hu, off_mm):
    # the box is 41 mm, so most or all of it is lesion here
    measured = measure_lesion(big_lesion(across, noise_hu), (70.0 + off_mm, 70.0, 70.0))
    assert measured["long_axis_mm"] == pytest.approx(across, rel=0.06)
    assert measured["contrast_hu"] == pytest.approx(-40, abs=5)
    assert measured["unclear"] is False
    json.dumps(measured)


def faint_lesion(across, noise_hu, seed):
    """Liver at 60 HU with a lesion of 30 HU, in coarse noise as in a real scan."""
    from scipy import ndimage

    noise = ndimage.gaussian_filter(np.random.default_rng(seed).normal(size=(140, 140, 140)), 1.5)
    return sitk.GetImageFromArray((np.where(ball(across), 30.0, 60.0) + noise * noise_hu / noise.std()).astype(np.float32))


@pytest.mark.parametrize("across, noise_hu, tries, least", [(45, 14, 8, 0), (70, 11, 4, 2)])
def test_a_faint_big_lesion_is_right_or_says_it_is_unclear(across, noise_hu, tries, least):
    found = [measure_lesion(faint_lesion(across, noise_hu, seed), MIDDLE) for seed in range(tries)]
    clear = [m["long_axis_mm"] for m in found if not m["unclear"]]
    assert clear == pytest.approx([across] * len(clear), rel=0.13)
    # not by calling everything unclear
    assert len(clear) >= least

def test_coarse_noise_is_measured_in_full():
    from app.tasks.lesion_change import _noise

    # pixels 4 mm apart still share some of it, which read 10% too low
    noise = sitk.GetArrayFromImage(faint_lesion(0, 14, 0))
    assert _noise(noise, 1.0) == pytest.approx(noise.std(), rel=0.05)


def test_a_big_lesion_between_liver_and_fat():
    array = np.full((140, 140, 140), 60.0, np.float32)
    array[:, 70:, :] = -100.0
    array[ball(50)] = 0.0
    measured = measure_lesion(sitk.GetImageFromArray(array), MIDDLE)
    assert measured["long_axis_mm"] == pytest.approx(50, rel=0.06)


def test_tracking_finds_a_lesion_that_used_to_be_bigger():
    now = measure_lesion(big_lesion(30), MIDDLE)
    before = measure_lesion(big_lesion(60), (76.0, 70.0, 70.0), like=now["contrast_hu"], around_hu=now["around_hu"])
    assert before["long_axis_mm"] == pytest.approx(60, rel=0.06)


def test_tracking_does_not_take_a_whole_organ_for_the_lesion():
    from app.tasks.lesion_change import NotSeen

    # a new bright lesion in a kidney: the earlier kidney in its fat has a like contrast
    kidney = sitk.GetImageFromArray(np.where(ball(60), 40.0, -100.0).astype(np.float32))
    with pytest.raises(NotSeen):
        measure_lesion(kidney, MIDDLE, like=60.0, around_hu=40.0)


def test_a_lesion_that_runs_into_a_wall_is_unclear():
    from app.tasks.track import _measure

    # a 20 mm node in fat, against muscle of its own HU
    array = np.where(ball(20, 80), 40.0, -100.0).astype(np.float32)
    array[:, 48:, :] = 40.0
    assert _measure(sitk.GetImageFromArray(array), (40.0, 40.0, 40.0))["spread"]["unclear"] is True
    assert _measure(liver_with_lesion()[0], (20.0, 20.0, 20.0))["spread"]["unclear"] is False

@pytest.mark.parametrize("across", [50, 60, 70])
def test_what_is_beyond_the_liver_is_not_noise(across):
    # 12 mm of liver around the lesion, then stripes of fat and soft tissue
    stripes = np.where((np.arange(140) // 10) % 2, -100.0, 40.0)[None, None, :]
    array = np.where(ball(across + 24), 100.0, np.broadcast_to(stripes, (140, 140, 140)))
    array = np.where(ball(across), 40.0, array) + np.random.default_rng(0).normal(0, 8, array.shape)
    measured = measure_lesion(sitk.GetImageFromArray(array.astype(np.float32)), MIDDLE)
    assert measured["long_axis_mm"] == pytest.approx(across, rel=0.06)
    assert measured["unclear"] is False


def in_the_lung(part):
    noise = np.random.default_rng(0).normal(0, 20, (140, 140, 140))
    return sitk.GetImageFromArray((np.where(part, 40.0, -850.0) + noise).astype(np.float32))


def vessel(across, start, end):
    """Where a vessel this many mm across is, running through the middle from x = start to end."""
    z, y, x = np.indices((140, 140, 140)) - 70
    return (z**2 + y**2 <= (across / 2) ** 2) & (x >= start) & (x <= end)


@pytest.mark.parametrize("start, end", [(0, 70), (-70, 70)])
def test_a_thick_vessel_is_left_out_of_the_size(start, end):
    measured = measure_lesion(in_the_lung(ball(25) | vessel(10, start, end)), MIDDLE)
    assert measured["long_axis_mm"] == pytest.approx(25, rel=0.12)
    assert measured["unclear"] is False


@pytest.mark.parametrize("across, vessel_mm", [(36, 10), (36, 16), (50, 14)])
def test_a_thicker_vessel_is_left_out_or_it_is_unclear(across, vessel_mm):
    measured = measure_lesion(in_the_lung(ball(across) | vessel(vessel_mm, 0, 48)), MIDDLE)
    assert measured["unclear"] or measured["long_axis_mm"] == pytest.approx(across, rel=0.12)


def test_long_and_lobed_lesions_are_not_vessels():
    z, y, x = np.indices((140, 140, 140)) - 70
    long = (z / 10) ** 2 + (y / 10) ** 2 + (x / 30) ** 2 <= 1
    lobes = ball(40) | (z**2 + y**2 + (x - 25) ** 2 <= 12.5**2)
    for part, across in ((long, 60), (lobes, 57.5)):
        measured = measure_lesion(in_the_lung(part), MIDDLE)
        assert measured["long_axis_mm"] == pytest.approx(across, rel=0.06)
        assert measured["unclear"] is False


def egg(z_mm, y_mm, x_mm):
    """Where an egg this big is, in the middle."""
    z, y, x = np.indices((140, 140, 140)) - 70
    return (z / z_mm) ** 2 + (y / y_mm) ** 2 + (x / x_mm) ** 2 <= 0.25


def blurry(part, lesion_hu, around_hu, slice_mm):
    """A scan blurred by 1 mm, its slices this thick, and MIDDLE still in the middle."""
    from scipy import ndimage

    array = ndimage.gaussian_filter(np.where(part, lesion_hu, around_hu).astype(float), 1.0)
    array += np.random.default_rng(0).normal(0, 10, array.shape)
    count = 140 // slice_mm
    array = array[: count * slice_mm].reshape(count, slice_mm, 140, 140).mean(axis=1)
    image = sitk.GetImageFromArray(array.astype(np.float32))
    image.SetSpacing((1.0, 1.0, float(slice_mm)))
    image.SetOrigin((0.0, 0.0, (slice_mm - 1) / 2))
    return image


@pytest.mark.parametrize("lesion_hu, around_hu", [(40.0, -850.0), (0.0, 100.0)])
@pytest.mark.parametrize("size, slice_mm", [
    ((20, 30, 38), 3), ((20, 20, 60), 3), ((18, 50, 50), 3), ((20, 30, 38), 5), ((20, 20, 60), 5)])
def test_a_blurry_lesion_on_thick_slices_is_not_too_small(size, slice_mm, lesion_hu, around_hu):
    image = blurry(egg(*size), lesion_hu, around_hu, slice_mm)
    # wherever the click is
    for off_mm in (0.0, 5.0):
        measured = measure_lesion(image, (70.0, 70.0 + off_mm, 70.0))
        assert measured["long_axis_mm"] == pytest.approx(max(size), rel=0.06)
        assert measured["unclear"] is False


@pytest.mark.parametrize("slice_mm", [1, 3])
def test_a_blurry_lesion_does_not_take_in_the_one_next_to_it(slice_mm):
    # 1 mm of lung in between, less than the blur
    z, y, x = np.indices((140, 140, 140)) - 70
    other = z**2 + y**2 + (x - 28) ** 2 <= 15**2
    measured = measure_lesion(blurry(ball(24) | other, 40.0, -850.0, slice_mm), MIDDLE)
    assert measured["long_axis_mm"] == pytest.approx(24, rel=0.07)


def on_the_chest_wall(across, off_mm, vessel=False):
    """A lung tumour with its centre off_mm from a 25 mm chest wall, air outside it, and that centre."""
    z, y, x = np.indices((140, 140, 140))
    array = np.where(x >= 115, -1000.0, np.where(x >= 90, 50.0, -850.0))
    if vessel:
        array[((z - 70) ** 2 + (y - 75) ** 2 <= 25) & (x > 40) & (x < 82)] = 40.0
    array[((z - 70) ** 2 + (y - 70) ** 2 + (x - 90 + off_mm) ** 2 <= across**2 / 4) & (x < 90)] = 40.0
    array += np.random.default_rng(0).normal(0, 10, array.shape)
    return sitk.GetImageFromArray(array.astype(np.float32)), (90.0 - off_mm, 70.0, 70.0)


@pytest.mark.parametrize("across, off_mm", [(15, 5), (25, 8), (40, 12)])
def test_a_tumour_on_the_chest_wall_is_measured_without_the_wall(across, off_mm):
    measured = measure_lesion(*on_the_chest_wall(across, off_mm))
    assert measured["long_axis_mm"] == pytest.approx(across, rel=0.1)
    assert measured["unclear"] is False


def test_a_big_vessel_running_into_it_is_unclear():
    assert measure_lesion(*on_the_chest_wall(25, 8, vessel=True))["unclear"] is True


def test_the_plain_chest_wall_is_not_a_tumour():
    image, _ = on_the_chest_wall(0, -60)
    assert measure_lesion(image, (88.0, 70.0, 70.0))["unclear"] is True