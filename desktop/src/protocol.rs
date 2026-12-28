//! How each scan was taken, and which earlier ones don't match the current
//! one. Another slice thickness or contrast phase alone can make a lesion
//! look changed.

use crate::pretty_date;
use crate::service::Scan;

/// As the service names them, in phase.py.
const PLAIN: &str = "no contrast";
const GIVEN: &str = "with contrast";

const TOLERANCE_MM: f64 = 0.1;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Match {
    Same,
    Differs,
    /// something isn't known, which must not look like a match
    CantTell,
}

#[derive(Debug, PartialEq)]
pub struct Note {
    pub text: String,
    /// known to differ, not just unknown
    pub warn: bool,
}

fn thickness(scan: &Scan) -> String {
    match scan.thickness_mm {
        Some(mm) => format!("{} mm", (mm * 100.0).round() / 100.0),
        None => "thickness unknown".into(),
    }
}

fn phase(scan: &Scan) -> String {
    if scan.phase.is_empty() { "phase unknown".into() } else { scan.phase.clone() }
}

fn match_thickness(a: &Scan, b: &Scan) -> Match {
    match (a.thickness_mm, b.thickness_mm) {
        (Some(a), Some(b)) if (a - b).abs() > TOLERANCE_MM => Match::Differs,
        (Some(_), Some(_)) => Match::Same,
        _ => Match::CantTell,
    }
}

pub fn match_phase(a: &Scan, b: &Scan) -> Match {
    let pair = [a.phase.as_str(), b.phase.as_str()];
    if pair.contains(&"") {
        return Match::CantTell;
    }
    // contrast in both, but not which phase
    if pair.contains(&GIVEN) && !pair.contains(&PLAIN) {
        return Match::CantTell;
    }
    // in the abdomen often two names for the same phase
    if pair.contains(&"portal venous") && pair.contains(&"venous") {
        return Match::CantTell;
    }
    if pair[0] == pair[1] { Match::Same } else { Match::Differs }
}

/// "1.25 mm · portal venous"
pub fn detail(scan: &Scan) -> String {
    format!("{} · {}", thickness(scan), phase(scan))
}

pub fn differs(scan: &Scan, current: &Scan) -> bool {
    match_thickness(scan, current) == Match::Differs || match_phase(scan, current) == Match::Differs
}

/// What to know before comparing sizes. The first scan is the current one.
pub fn notes(scans: &[Scan]) -> Vec<Note> {
    let Some((current, earlier)) = scans.split_first() else { return vec![] };
    let checks: [(&str, fn(&Scan, &Scan) -> Match, fn(&Scan) -> String); 2] =
        [("Slice thickness", match_thickness, thickness), ("Contrast phase", match_phase, phase)];

    let mut notes = vec![];
    for (what, compare, say) in checks {
        for (result, verdict, why) in [
            (Match::Differs, "differs", " This alone can make a lesion look changed."),
            (Match::CantTell, "can't be compared", ""),
        ] {
            let those: Vec<String> = earlier
                .iter()
                .filter(|s| compare(s, current) == result)
                .map(|s| format!("{} {}", pretty_date(&s.study_date), say(s)))
                .collect();
            if !those.is_empty() {
                notes.push(Note {
                    text: format!("{what} {verdict}: {}, current {}.{why}", those.join(", "), say(current)),
                    warn: result == Match::Differs,
                });
            }
        }
    }
    notes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan(date: &str, thickness_mm: Option<f64>, phase: &str) -> Scan {
        Scan {
            patient_id: "P1".into(),
            study_date: date.into(),
            study_uid: "1".into(),
            series_uid: "2".into(),
            slices: 315,
            thickness_mm,
            phase: phase.into(),
            axial: None,
            kernel: String::new(),
        }
    }

    #[test]
    fn a_scan_says_how_it_was_taken() {
        assert_eq!(detail(&scan("1", Some(1.25), "portal venous")), "1.25 mm · portal venous");
        assert_eq!(detail(&scan("1", Some(5.0), "no contrast")), "5 mm · no contrast");
        assert_eq!(detail(&scan("1", None, "")), "thickness unknown · phase unknown");
    }

    #[test]
    fn matching_scans_say_nothing() {
        let scans = [scan("20250701", Some(1.25), "arterial"), scan("20240101", Some(1.2499), "arterial")];
        assert!(notes(&scans).is_empty());
        assert!(!differs(&scans[1], &scans[0]));
        assert!(notes(&scans[..1]).is_empty());
        assert!(notes(&[]).is_empty());
    }

    #[test]
    fn a_difference_is_named_with_both_values() {
        let scans = [
            scan("20250701", Some(1.25), "portal venous"),
            scan("20250101", Some(1.25), "portal venous"),
            scan("20240101", Some(5.0), "no contrast"),
        ];
        let said = notes(&scans);
        assert_eq!(said.len(), 2);
        assert!(said.iter().all(|n| n.warn));
        assert_eq!(said[0].text, "Slice thickness differs: 2024-01-01 5 mm, current 1.25 mm. This alone can make a lesion look changed.");
        assert_eq!(said[1].text, "Contrast phase differs: 2024-01-01 no contrast, current portal venous. This alone can make a lesion look changed.");
        assert!(differs(&scans[2], &scans[0]) && !differs(&scans[1], &scans[0]));
    }

    #[test]
    fn unknown_never_looks_like_a_match() {
        for (a, b) in [("", ""), ("", "arterial"), (GIVEN, GIVEN), (GIVEN, "arterial"), ("venous", "portal venous")] {
            let scans = [scan("2", Some(1.0), a), scan("1", Some(1.0), b)];
            let said = notes(&scans);
            assert_eq!(said.len(), 1, "{a} and {b}");
            assert!(!said[0].warn && said[0].text.starts_with("Contrast phase can't be compared"));
            assert!(!differs(&scans[1], &scans[0]));
        }
        assert_eq!(match_phase(&scan("1", None, GIVEN), &scan("2", None, PLAIN)), Match::Differs);
        assert_eq!(match_thickness(&scan("1", None, ""), &scan("2", Some(1.0), "")), Match::CantTell);
    }
}
