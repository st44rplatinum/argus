"""The contrast phase read from a description, and nothing else of it."""

import pytest
from pydicom.dataset import Dataset

from app.phase import GIVEN, PHASES, PLAIN, contrast_phase, phase_from_text

@pytest.mark.parametrize(
    "text, phase",
    [
        ("ABD PORTAL VENOUS 1.25", "portal venous"),
        ("Portovenous phase", "portal venous"),
        ("ABD ART1.25MM", "arterial"),
        ("Late arterial", "arterial"),
        ("Abdomen_VEN_5.0_B30f", "venous"),
        ("Delayed 5 min", "delayed"),
        ("Nephrographic", "nephrographic"),
        ("CHEST W/O CONTRAST", PLAIN),
        ("CHEST W/O", PLAIN),
        ("Chest w/o 5.0", PLAIN),
        ("CT wo IV contrast", PLAIN),
        ("Non-contrast 5mm", PLAIN),
        ("Pre-contrast", PLAIN),
        ("NATIVE", PLAIN),
        ("unenhanced", PLAIN),
        ("ABD (C-)", PLAIN),
        ("ABD C+", GIVEN),
        ("CHEST +C 3mm", GIVEN),
        ("Post contrast", GIVEN),
        ("CHEST WITH CONTRAST", GIVEN),
        ("Arterial + portal", GIVEN),
        ("Αρτηριακή φάση", "arterial"),
        ("ΠΥΛΑΙΑ ΦΑΣΗ", "portal venous"),
        ("φλεβική", "venous"),
        ("Καθυστερημένη λήψη", "delayed"),
        ("Χωρίς σκιαγραφικό", PLAIN),
        ("Με σκιαγραφικό", GIVEN),
        ("CHEST WO", PLAIN),
        ("THORAX NC", PLAIN),
        ("ΧΩΡΙΣ IV", PLAIN),
        ("ΧΩΡΙΣ IV ΣΚΙΑΓΡΑΦΙΚΟ", PLAIN),
        ("ΑΠΛΗ", PLAIN),
    ],
)
def test_the_phase_is_read(text, phase):
    assert phase_from_text(text) == phase
    assert phase in PHASES


@pytest.mark.parametrize(
    "text",
    ["ABD C+/-", "C- / C+", "With and without contrast", "CT ABD W/WO CONTRAST", "CT W/ & W/O CONTRAST",
     "Pre and post contrast", "με και χωρίς σκιαγραφικό", "Native arterial", "ABD W/O & W/ CONTRAST", "ABD W/WO",
     "ABD WO/W"],
)
def test_both_at_once_is_not_guessed(text):
    assert phase_from_text(text) == ""


@pytest.mark.parametrize(
    "text",
    ["", "Lung 1.0 B70", "C-SPINE 2.0", "THORAX 70s delay", "Post op chest", "POST-OP", "Oral contrast",
     "ABD W/O ORAL CONTRAST", "ABD WO ORAL CONTRAST", "ΑΠΛΑΣΙΑ ΠΝΕΥΜΟΝΑ", "PAPADOPOULOS MARTHA", "STUART VENTER"],
)
def test_nothing_about_contrast(text):
    assert phase_from_text(text) is None


def series(**tags) -> Dataset:
    ds = Dataset()
    for keyword, value in tags.items():
        setattr(ds, keyword, value)
    return ds


def test_the_contrast_tag_is_used_when_the_description_says_nothing():
    assert contrast_phase(series(ContrastBolusAgent="OMNIPAQUE 350")) == GIVEN
    assert contrast_phase(series(ContrastBolusAgent="IV and oral")) == GIVEN
    # some scanners copy it onto the plain series of the same examination
    assert contrast_phase(series(SeriesDescription="NATIVE", ContrastBolusAgent="OMNIPAQUE")) == PLAIN
    assert contrast_phase(series(SeriesDescription="CHEST W/O", ContrastBolusAgent="OMNIPAQUE")) == PLAIN
    for text in ("CHEST WO", "THORAX NC", "ΧΩΡΙΣ IV", "ΑΠΛΗ"):
        assert contrast_phase(series(SeriesDescription=text, ContrastBolusAgent="OMNIPAQUE")) == PLAIN


@pytest.mark.parametrize(
    "tags",
    [{}, {"ContrastBolusAgent": ""}, {"ContrastBolusAgent": "NONE"},
     {"ContrastBolusAgent": "GASTROGRAFIN", "ContrastBolusRoute": "ORAL"}],
)
def test_an_empty_tag_does_not_mean_no_contrast(tags):
    assert contrast_phase(series(**tags)) == ""


def test_no_text_comes_through():
    name = "Papadopoulos Maria"
    for description in (name, f"{name} ABD PORTAL", f"{name} C+", f"NATIVE {name}"):
        assert contrast_phase(series(SeriesDescription=description, ContrastBolusAgent=name)) in PHASES