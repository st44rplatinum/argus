//! one exam is stored as several series: phases, thicknesses, kernels. it is
//! one visit, and one of its series stands for it: the one the doctor picked,
//! the one used last time, or the one most like the current scan.

use std::cmp::Reverse;
use std::collections::BTreeMap;

use crate::protocol::{Match, match_phase};
use crate::service::Scan;

/// fewer slices are only a check of when the contrast arrives.
const FEWEST_SLICES: usize = 10;

/// a patient's series by visit, the newest visit first, and in each the best
/// one to measure first. results are kept by date, so a day is a visit.
pub fn visits(scans: impl IntoIterator<Item = Scan>) -> Vec<Vec<Scan>> {
    let mut days: BTreeMap<String, Vec<Scan>> = BTreeMap::new();
    for scan in scans {
        days.entry(scan.study_date.clone()).or_default().push(scan);
    }
    let mut visits: Vec<Vec<Scan>> = days.into_values().rev().collect();
    for visit in &mut visits {
        // coronal and sagittal copies can't be shown
        if visit.iter().any(|s| s.axial != Some(false)) {
            visit.retain(|s| s.axial != Some(false));
        }
        visit.sort_by_cached_key(worth);
    }
    visits
}

/// one series for each visit, the current scan first. `last` is what was used
/// last time, the current scan of then first. `pick` is a series of the newest
/// visit the doctor wants as the current scan.
pub fn choose(visits: &[Vec<Scan>], last: &[String], pick: Option<&str>) -> Vec<Scan> {
    let Some((newest, earlier)) = visits.split_first() else { return vec![] };
    let marked_on = last.first().map(String::as_str);
    let before = visits.iter().find_map(|visit| by_uid(visit, marked_on));
    let current = by_uid(newest, pick)
        .or_else(|| by_uid(newest, marked_on))
        .or_else(|| before.map(|scan| closest(newest, scan)))
        .unwrap_or(&newest[0]);

    // when the current scan was swapped, the earlier ones are matched to it anew
    let keep = pick.is_none() || pick == marked_on;
    let earlier = earlier.iter().map(|visit| {
        let same = by_uid(visit, marked_on).or_else(|| used(visit, last)).filter(|_| keep);
        same.unwrap_or_else(|| closest(visit, current))
    });
    std::iter::once(current).chain(earlier).cloned().collect()
}

fn by_uid<'a>(visit: &'a [Scan], uid: Option<&str>) -> Option<&'a Scan> {
    visit.iter().find(|s| Some(s.series_uid.as_str()) == uid)
}

/// the series of a visit used last time. none if there are several, saved when
/// each one still counted as a visit.
fn used<'a>(visit: &'a [Scan], last: &[String]) -> Option<&'a Scan> {
    let mut known = visit.iter().filter(|s| last.contains(&s.series_uid));
    let one = known.next()?;
    known.next().is_none().then_some(one)
}

fn closest<'a>(visit: &'a [Scan], to: &Scan) -> &'a Scan {
    visit.iter().min_by_key(|s| unlike(s, to)).unwrap_or(&visit[0])
}

/// how different two series are, what matters most first.
fn unlike(a: &Scan, b: &Scan) -> (bool, u8, bool, u32, bool, usize) {
    let phase = match match_phase(a, b) {
        Match::Same => 0,
        Match::CantTell => 1,
        Match::Differs => 2,
    };
    let thickness = match (hundredths(a), hundredths(b)) {
        (Some(a), Some(b)) => a.abs_diff(b),
        _ => u32::MAX,
    };
    (
        a.slices < FEWEST_SLICES,
        phase,
        sharp(&a.kernel) != sharp(&b.kernel),
        thickness,
        a.kernel != b.kernel,
        a.slices.abs_diff(b.slices),
    )
}

/// sorts the best one to measure first, for a patient with nothing marked yet.
/// only a first guess: the doctor sees which one it is and can pick another.
fn worth(scan: &Scan) -> (bool, bool, u8, (u8, u32), Reverse<usize>, String) {
    let phase = match scan.phase.as_str() {
        "portal venous" | "venous" => 0,
        "with contrast" => 1,
        "" => 3,
        "no contrast" => 4,
        _ => 2,
    };
    let thickness = match hundredths(scan) {
        Some(mm @ 100..=500) => (0, mm),
        // thinner is noisy, and slow to line up
        Some(mm @ 0..100) => (1, mm),
        Some(mm) => (2, mm),
        None => (3, 0),
    };
    (
        scan.slices < FEWEST_SLICES,
        sharp(&scan.kernel),
        phase,
        thickness,
        Reverse(scan.slices),
        scan.series_uid.clone(),
    )
}

/// slice thickness in 0.01 mm.
fn hundredths(scan: &Scan) -> Option<u32> {
    scan.thickness_mm.map(|mm| (mm * 100.0).round() as u32)
}

/// whether a kernel is made for lung or bone. the noise it leaves in soft
/// tissue hides where a lesion ends.
fn sharp(kernel: &str) -> bool {
    let kernel = kernel.trim().to_uppercase();
    if ["LUNG", "BONE", "EDGE"].iter().any(|word| kernel.contains(word)) {
        return true;
    }
    let number: String = kernel.chars().skip_while(|c| !c.is_ascii_digit()).take_while(char::is_ascii_digit).collect();
    match number.parse::<u32>() {
        // Canon's start at 30, "B30f" and "Br40d" are soft
        Ok(n) => n >= if kernel.starts_with("FC") { 30 } else { 50 },
        Err(_) => matches!(kernel.as_str(), "D" | "E" | "L"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan(uid: &str, date: &str, thickness_mm: f64, phase: &str, kernel: &str) -> Scan {
        Scan {
            patient_id: "P1".into(),
            study_date: date.into(),
            study_uid: date.into(),
            series_uid: uid.into(),
            slices: 300,
            thickness_mm: Some(thickness_mm),
            phase: phase.into(),
            axial: Some(true),
            kernel: kernel.into(),
        }
    }

    /// a usual abdomen: before contrast, two phases, a thick copy and a sharp one.
    fn exam(name: &str, date: &str) -> Vec<Scan> {
        vec![
            scan(&format!("{name}-plain"), date, 5.0, "no contrast", "B30f"),
            scan(&format!("{name}-arterial"), date, 1.25, "arterial", "B30f"),
            scan(&format!("{name}-sharp"), date, 1.25, "portal venous", "B70f"),
            scan(&format!("{name}-thick"), date, 5.0, "portal venous", "B30f"),
            scan(&format!("{name}-portal"), date, 1.25, "portal venous", "B30f"),
        ]
    }

    fn two_visits() -> Vec<Vec<Scan>> {
        visits(exam("a", "20240101").into_iter().chain(exam("b", "20250701")))
    }

    fn uids(scans: &[Scan]) -> Vec<&str> {
        scans.iter().map(|s| s.series_uid.as_str()).collect()
    }

    fn last(uids: &[&str]) -> Vec<String> {
        uids.iter().map(|uid| uid.to_string()).collect()
    }

    #[test]
    fn an_exam_is_one_visit() {
        let found = two_visits();
        assert_eq!(found.len(), 2);
        assert_eq!(uids(&found[0]), ["b-portal", "b-thick", "b-arterial", "b-plain", "b-sharp"]);
        assert_eq!(found[1][0].study_date, "20240101");
        assert!(visits(vec![]).is_empty() && choose(&[], &[], None).is_empty());
    }

    #[test]
    fn copies_that_cannot_be_shown_are_left_out() {
        let coronal = Scan { axial: Some(false), ..scan("coronal", "1", 1.0, "portal venous", "B30f") };
        let unknown = Scan { axial: None, ..scan("unknown", "1", 5.0, "", "") };
        assert_eq!(uids(&visits(vec![coronal.clone(), unknown])[0]), ["unknown"]);
        // with nothing else the visit stays, and opening it says why
        assert_eq!(uids(&visits(vec![coronal])[0]), ["coronal"]);
    }

    #[test]
    fn a_few_slices_are_never_the_first_choice() {
        let timing = Scan { slices: 4, ..scan("timing", "1", 1.25, "portal venous", "B30f") };
        let plain = scan("plain", "1", 5.0, "no contrast", "B30f");
        let found = visits(vec![timing, plain]);
        assert_eq!(uids(&found[0]), ["plain", "timing"]);
    }

    #[test]
    fn earlier_visits_are_measured_on_the_same_kind_of_series() {
        let found = two_visits();
        assert_eq!(uids(&choose(&found, &[], None)), ["b-portal", "a-portal"]);
        assert_eq!(uids(&choose(&found, &[], Some("b-arterial"))), ["b-arterial", "a-arterial"]);
        assert_eq!(uids(&choose(&found, &[], Some("b-sharp"))), ["b-sharp", "a-sharp"]);
        assert_eq!(uids(&choose(&found, &[], Some("b-thick"))), ["b-thick", "a-thick"]);
    }

    #[test]
    fn what_was_used_last_time_stays() {
        let found = two_visits();
        let saved = last(&["b-thick", "a-arterial"]);
        assert_eq!(uids(&choose(&found, &saved, None)), ["b-thick", "a-arterial"]);
        assert_eq!(uids(&choose(&found, &saved, Some("b-thick"))), ["b-thick", "a-arterial"]);
        // another current scan: the earlier one follows it
        assert_eq!(uids(&choose(&found, &saved, Some("b-portal"))), ["b-portal", "a-portal"]);
    }

    #[test]
    fn a_new_visit_goes_on_with_the_same_kind() {
        let found = visits([exam("a", "20240101"), exam("b", "20250701"), exam("c", "20260101")].concat());
        let saved = last(&["b-arterial", "a-thick"]);
        assert_eq!(uids(&choose(&found, &saved, None)), ["c-arterial", "b-arterial", "a-thick"]);
    }

    #[test]
    fn work_saved_when_each_series_was_a_visit_still_opens() {
        let found = two_visits();
        let saved = last(&["b-arterial", "b-portal", "b-thick", "a-plain", "a-arterial", "a-portal"]);
        assert_eq!(uids(&choose(&found, &saved, None)), ["b-arterial", "a-arterial"]);
        // and with a new visit on top, the scan it was marked on is kept
        let more = visits([exam("a", "20240101"), exam("b", "20250701"), exam("c", "20260101")].concat());
        assert_eq!(uids(&choose(&more, &saved, None)), ["c-arterial", "b-arterial", "a-arterial"]);
    }

    #[test]
    fn lung_and_bone_kernels_are_sharp() {
        for kernel in ["B70f", "Bl57d", "I70f", "LUNG", "BONEPLUS", "FC52", "FC30", "L", "D"] {
            assert!(sharp(kernel), "{kernel}");
        }
        for kernel in ["B30f", "Br40d", "Qr40", "STANDARD", "SOFT", "FC08", "FC18", "B", "C", ""] {
            assert!(!sharp(kernel), "{kernel}");
        }
    }
}
