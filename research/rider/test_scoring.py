import numpy as np
import pytest

from scoring import (
    reference_long_axis_mm,
    is_false_positive,
    is_size_right,
    rate_with_95_ci,
    verdict_from_all_tumors,
)


def rectangle(width, height, x=0):
    return np.array([[x, 0], [x + width, 0], [x + width, height], [x, height]])


# Reference long axis

def test_reference_long_axis_rectangle():
    assert reference_long_axis_mm([rectangle(40, 30)]) == pytest.approx(50.0)


def test_reference_long_axis_circle():
    # the diagonal of the box around it would give 42.4
    angle = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    circle = np.column_stack([15 * np.cos(angle), 15 * np.sin(angle)])

    assert reference_long_axis_mm([circle]) == pytest.approx(30.0)


def test_separate_shapes_are_never_joined():
    shapes = [rectangle(3, 4), rectangle(3, 4, x=100)]

    assert reference_long_axis_mm(shapes) == pytest.approx(5.0)


def test_longest_contour_wins_wherever_it_is():
    shapes = [rectangle(3, 4), rectangle(40, 30), rectangle(6, 8)]

    assert reference_long_axis_mm(shapes) == pytest.approx(50.0)


# False positives

def test_false_positive_intervals_overlap():
    assert not is_false_positive(25.0, 0.4, 25.6, 0.3)


def test_false_positive_intervals_do_not_overlap():
    assert is_false_positive(25.0, 0.4, 26.0, 0.3)


def test_false_positive_when_the_second_scan_is_smaller():
    assert is_false_positive(26.0, 0.3, 25.0, 0.4)


def test_exact_tie_is_not_a_change():
    assert not is_false_positive(25.0, 0.5, 26.0, 0.5)


# Size, always (argus a, reference a, argus b, reference b)

def test_size_right():
    assert is_size_right(35.0, 30.0, 31.0, 30.0)


def test_size_wrong():
    assert not is_size_right(37.0, 30.0, 31.0, 30.0)


@pytest.mark.parametrize("argus, right", [(35.9, True), (36.1, False), (24.1, True), (23.9, False)])
def test_size_limit_is_20_percent_on_either_scan(argus, right):
    assert is_size_right(argus, 30.0, 30.0, 30.0) == right
    assert is_size_right(30.0, 30.0, argus, 30.0) == right


def test_each_scan_has_its_own_reference():
    # 32 mm is close to scan a's outline, but 23% off its own
    assert not is_size_right(31.0, 30.0, 32.0, 26.0)


# A refused scan must never be scored

@pytest.mark.parametrize("missing", [None, float("nan")])
def test_missing_measurement_stops_the_scoring(missing):
    with pytest.raises(ValueError):
        is_false_positive(missing, 0.4, 25.0, 0.3)

    with pytest.raises(ValueError):
        is_false_positive(25.0, 0.4, 25.0, missing)

    with pytest.raises(ValueError):
        is_size_right(30.0, 30.0, missing, 30.0)


# Rates

def test_rate_zero_of_28():
    rate, lower, upper = rate_with_95_ci(0, 28)

    assert rate == pytest.approx(0.0)
    assert lower == pytest.approx(0.0)
    assert upper == pytest.approx(12.3, abs=0.1)


def test_rate_three_of_28():
    rate, lower, upper = rate_with_95_ci(3, 28)

    assert rate == pytest.approx(10.7142857)
    assert lower == pytest.approx(2.3, abs=0.1)
    assert upper == pytest.approx(28.2, abs=0.1)


def test_invalid_rate_inputs():
    with pytest.raises(ValueError):
        rate_with_95_ci(-1, 28)

    with pytest.raises(ValueError):
        rate_with_95_ci(29, 28)

    with pytest.raises(ValueError):
        rate_with_95_ci(0, 0)


# Verdict

def verdict(measured=28, false_positives=0, wrong_sizes=0):
    """The verdict on 28 tumours, with the ones not measured refused."""
    refused = [None] * (28 - measured)
    return verdict_from_all_tumors(
        false_positives=[True] * false_positives + [False] * (measured - false_positives) + refused,
        sizes_right=[False] * wrong_sizes + [True] * (measured - wrong_sizes) + refused,
    )


def test_verdict_two_false_positives_pass():
    assert verdict(false_positives=2) == "pass"


def test_verdict_three_false_positives_fail():
    assert verdict(false_positives=3) == "fail"


def test_verdict_five_wrong_sizes_pass():
    assert verdict(wrong_sizes=5) == "pass"


def test_verdict_six_wrong_sizes_fail():
    assert verdict(wrong_sizes=6) == "fail"


def test_verdict_needs_20_measured():
    assert verdict(measured=19) == "no answer"
    assert verdict(measured=20) == "pass"


def test_one_refusal_does_not_hide_a_failure():
    assert verdict(measured=27, false_positives=3) == "fail"


def test_limits_are_percentages_of_the_measured_tumours():
    # 5 wrong sizes leave 79.2% right out of 24, and exactly 80% out of 25
    assert verdict(measured=24, wrong_sizes=5) == "fail"
    assert verdict(measured=25, wrong_sizes=5) == "pass"
    # exactly 10% is not above 10%
    assert verdict(measured=20, false_positives=2) == "pass"


def test_a_lost_tumour_is_an_error():
    with pytest.raises(ValueError):
        verdict_from_all_tumors(false_positives=[False] * 27, sizes_right=[True] * 27)


def test_refused_in_only_one_list_is_an_error():
    with pytest.raises(ValueError):
        verdict_from_all_tumors(false_positives=[None] + [False] * 27, sizes_right=[True] * 28)


@pytest.mark.parametrize("value", [float("nan"), 1, "False"])
def test_anything_but_true_false_or_none_is_an_error(value):
    with pytest.raises(ValueError):
        verdict_from_all_tumors(false_positives=[value] + [False] * 27, sizes_right=[True] * 28)


def test_verdict_takes_what_the_other_functions_return():
    mm = np.float64(25.0)
    false_positives = [is_false_positive(mm, 0.4, mm + 0.6, 0.3)] * 28
    sizes_right = [is_size_right(mm, 25.0, mm, 25.0)] * 28

    assert verdict_from_all_tumors(false_positives=false_positives, sizes_right=sizes_right) == "pass"
