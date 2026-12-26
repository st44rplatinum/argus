"""Which contrast phase a CT series was taken in, from what the scanner wrote.

A series description is typed by hand and can hold a name, so none of it goes
any further than this file. Every answer is one of PHASES, or "" when it can't
be told.
"""

from __future__ import annotations

import re
import unicodedata

PLAIN = "no contrast"
GIVEN = "with contrast"  # and the phase isn't stated

# matched as whole words, on text put through _words()
_PHASE_WORDS = {
    "arterial": r"ARTERIAL|ARTERIELL\w*|ART|HAP|ΑΡΤΗΡΙΑΚ\w*",
    "portal venous": r"PORTAL|PORTOVENOUS|PORTALVENOUS|PVP|PV PHASE|ΠΥΛΑΙ\w*",
    "venous": r"VENOUS|VEN|ΦΛΕΒΙΚ\w*",
    "nephrographic": r"NEPHROGRAPHIC|NEPHROGRAM|ΝΕΦΡΟΓΡΑΦΙΚ\w*",
    # not "DELAY" alone: "70s delay" is when the scan started
    "delayed": r"DELAYED|DELAY PHASE|LATE PHASE|EQUILIBRIUM|EXCRETORY|UROGRAPHIC"
    r"|ΚΑΘΥΣΤΕΡΗΜΕΝ\w*|ΟΨΙΜ\w*|ΑΠΕΚΚΡΙΤΙΚ\w*",
}
PHASES = (PLAIN, GIVEN, *_PHASE_WORDS)

_SIDE = r"(?:WITH|W|WITHOUT|W O|WO|PRE|POST|ΜΕ|ΧΩΡΙΣ|ΑΝΕΥ|ΠΡΟ|ΜΕΤΑ)"
_BOTH = rf"{_SIDE} (?:AND|OR|ΚΑΙ) {_SIDE}|W W ?O|W ?O W|PRE POST"
_NOT_IV = r"(?:W ?O )?(?:ORAL|RECTAL|PO|HIGH|LOW) CONTRAST"
_PLAIN = (
    r"(?:WITHOUT|W O|WO|NO|NON|PRE) (?:IV )?(?:CONTRAST|CON|CM)|NONCONTRAST|PRECONTRAST"
    r"|NCCT|NECT|UNENHANCED|NONENHANCED|NON ENHANCED|NATIVE|NATIV|PLAIN"
    r"|(?:ΧΩΡΙΣ|ΑΝΕΥ|ΠΡΟ) (?:ΕΝΔΟΦΛΕΒΙ\w* |IV )?ΣΚΙΑΓΡΑΦΙΚ\w*"
    # nothing after them. kept last, so the longer ones above match first
    r"|W ?O|NC|(?:ΧΩΡΙΣ|ΑΝΕΥ|ΠΡΟ) (?:I ?V|ΕΝΔΟΦΛΕΒΙ\w*)|ΑΠΛΗΣ?|ΑΠΛΟ|ΑΠΛΕΣ"
)
_CONTRAST = r"CONTRAST|POSTCONTRAST|CECT|ΣΚΙΑΓΡΑΦΙΚ\w*"

# "C+" and "C-", which _words() would lose. Only standing alone: "C-SPINE" is a neck.
_BOTH_SIGNS = re.compile(r"C\s?\+\s?/\s?-|C\s?-\s?/\s?\+|\+\s?/\s?-\s?C")
_PLUS = re.compile(r"(?:^|[\s_(/,])(?:C\+|\+C)(?=$|[\s_)/,])")
_MINUS = re.compile(r"(?:^|[\s_(/,])(?:C-|-C)(?=$|[\s_)/,])")


def _words(text: str) -> str:
    """Upper case, no accents, single spaces, and "ART5MM" as "ART 5 MM"."""
    text = "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c)).upper()
    text = re.sub(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])", " ", text)
    return re.sub(r"[\W_]+", " ", text).strip()


def _has(pattern: str, words: str) -> bool:
    return re.search(rf"\b(?:{pattern})\b", words) is not None


def _without(pattern: str, words: str) -> str:
    return re.sub(rf"\b(?:{pattern})\b", " ", words)


def phase_from_text(text: str) -> str | None:
    """The phase a description names, None when it doesn't mention contrast.

    "" when it contradicts itself or covers several scans at once.
    """
    raw = text.upper()
    words = _words(text)
    if _BOTH_SIGNS.search(raw) or _has(_BOTH, words):
        return ""

    words = _without(_NOT_IV, words)
    plain = _has(_PLAIN, words) or _MINUS.search(raw) is not None
    words = _without(_PLAIN, words)
    contrast = _has(_CONTRAST, words) or _PLUS.search(raw) is not None
    phases = [name for name, pattern in _PHASE_WORDS.items() if _has(pattern, words)]
    if "portal venous" in phases and "venous" in phases:
        phases.remove("venous")

    if plain:
        return "" if contrast or phases else PLAIN
    if len(phases) == 1:
        return phases[0]
    return GIVEN if contrast or phases else None


def contrast_phase(dataset) -> str:
    """The phase of a slice's series: one of PHASES, or "" when it can't be told."""
    phase = phase_from_text(str(dataset.get("SeriesDescription", "") or ""))
    if phase is not None:
        return phase
    # a filled contrast tag says it was given; an empty one says nothing,
    # because many scanners never fill it
    agent = _words(str(dataset.get("ContrastBolusAgent", "") or ""))
    if not agent or re.match(r"(?:NO|NONE|NON|N|NA|0|WITHOUT)\b", agent):
        return ""
    how = f"{agent} {_words(str(dataset.get('ContrastBolusRoute', '') or ''))}"
    if _has(r"ORAL|RECTAL|PER OS|PO", how) and not _has(r"IV|INTRAVENOUS", how):
        return ""
    return GIVEN
