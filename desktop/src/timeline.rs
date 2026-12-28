//! A tracking result, and the sum of long axes the way Timeline.tsx does it.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Track {
    pub dates: Vec<String>,
    pub lesions: Vec<Tracked>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tracked {
    pub id: usize,
    pub measurements: Vec<Measurement>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Measurement {
    pub date: String,
    pub seen: bool,
    #[serde(default)]
    pub volume_mm3: f64,
    #[serde(default)]
    pub long_axis_mm: f64,
    #[serde(default)]
    pub short_axis_mm: f64,
    /// average of the lesion without its edge. None in results saved before this
    pub mean_hu: Option<f64>,
    #[serde(default)]
    pub reason: String,
    /// argus could not measure it, which doesn't say that it isn't there
    #[serde(default)]
    pub unmeasured: bool,
    /// where it was looked for, mm in that scan
    pub point: Option<[f64; 3]>,
    pub outline: Option<Outline>,
    pub spread: Option<Spread>,
    /// inside an outline the doctor drew, so one slice and no volume
    #[serde(default)]
    pub by_hand: bool,
    /// what argus measured itself, while a drawing is in its place
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub own: Option<Box<Measurement>>,
}

/// What grew, in that scan's own voxels.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Outline {
    pub slice: usize,
    pub edge: Vec<[usize; 2]>,
    pub long_axis: Vec<[usize; 2]>,
}

/// The shortest and longest long axis when measured again from nearby
/// points and with the edge drawn a little in or out.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Spread {
    pub low_mm: f64,
    pub high_mm: f64,
    pub tries: usize,
    pub measured: usize,
    /// argus can't tell where the lesion ends, so the size can be wrong
    #[serde(default)]
    pub unclear: bool,
}

impl Spread {
    /// How far the long axis moved from `mm`, whichever side is further.
    pub fn plus_minus(&self, mm: f64) -> f64 {
        (self.high_mm - mm).max(mm - self.low_mm)
    }
}

/// how far off a line drawn by hand is taken to be: a share of its length,
/// and at least a pixel or two
const HAND_SHARE: f64 = 0.08;
const HAND_MM: f64 = 1.0;

impl Measurement {
    pub fn unclear(&self) -> bool {
        self.spread.as_ref().is_some_and(|s| s.unclear)
    }

    /// how far off the long axis can be. None in results saved before spreads
    fn plus_minus(&self) -> Option<f64> {
        if self.by_hand {
            return Some((HAND_SHARE * self.long_axis_mm).max(HAND_MM));
        }
        self.spread.as_ref().map(|s| s.plus_minus(self.long_axis_mm))
    }
}

impl Tracked {
    pub fn at(&self, date: &str) -> Option<&Measurement> {
        self.measurements.iter().find(|m| m.date == date && m.seen)
    }

    pub fn first_seen(&self) -> Option<&Measurement> {
        self.measurements.iter().find(|m| m.seen)
    }

    /// whether it still has scans argus could not measure it on
    pub fn unmeasured(&self) -> bool {
        self.measurements.iter().any(|m| m.unmeasured)
    }
}

pub fn change(from: f64, to: f64) -> String {
    format!("{:+.0}%", (to - from) / from * 100.0)
}

/// "45 HU". a whole number first, or -0.3 would read "-0 HU"
pub fn hu_text(hu: f64) -> String {
    format!("{} HU", hu.round() as i64)
}

#[derive(Debug, PartialEq)]
pub struct Sum {
    pub date: String,
    pub seen: usize,
    /// None when a lesion of the baseline is missing that day
    pub mm: Option<f64>,
    /// one of the sizes in it has an unclear edge, so the sum can be wrong
    pub unclear: bool,
}

#[derive(Debug, PartialEq)]
pub struct Sums {
    pub baseline: Option<String>,
    pub targets: usize,
    pub rows: Vec<Sum>,
    /// lesions first seen after the baseline: (id, date)
    pub later: Vec<(usize, String)>,
    /// lesions without a size at the baseline because argus could not measure
    /// them. they may have been there
    pub unmeasured: Vec<usize>,
}

/// Only lesions present at the first measured scan count. A lesion that
/// turned up later would make the sums compare different things, and a
/// missing one would look like a response.
pub fn sums(track: &Track) -> Sums {
    let baseline = track.dates.iter().find(|d| track.lesions.iter().any(|l| l.at(d).is_some())).cloned();
    let targets: Vec<&Tracked> = match &baseline {
        Some(b) => track.lesions.iter().filter(|l| l.at(b).is_some()).collect(),
        None => vec![],
    };
    let rows = track
        .dates
        .iter()
        .map(|date| {
            let seen: Vec<&Measurement> = targets.iter().filter_map(|l| l.at(date)).collect();
            let complete = !targets.is_empty() && seen.len() == targets.len();
            Sum {
                date: date.clone(),
                seen: seen.len(),
                mm: complete.then(|| seen.iter().map(|m| m.long_axis_mm).sum()),
                unclear: seen.iter().any(|m| m.unclear()),
            }
        })
        .collect();
    let (unmeasured, later): (Vec<&Tracked>, Vec<&Tracked>) =
        track.lesions.iter().filter(|l| !targets.iter().any(|t| t.id == l.id)).partition(|l| l.unmeasured());
    let later = later.iter().filter_map(|l| l.first_seen().map(|m| (l.id, m.date.clone()))).collect();
    Sums { baseline, targets: targets.len(), rows, later, unmeasured: unmeasured.iter().map(|l| l.id).collect() }
}

fn size(m: &Measurement) -> String {
    let note = match (m.by_hand, m.unclear()) {
        (true, _) => " (drawn by hand)",
        (_, true) => " (edge not clear, check the outline)",
        _ => "",
    };
    format!("{:.1} × {:.1} mm{note}", m.long_axis_mm, m.short_axis_mm)
}

/// Plain text for the report. Facts only: whether that is a response or
/// progression is the radiologist's call. `label` says what to call each
/// lesion, and `notes` what else to know before comparing the sizes.
pub fn summary(track: &Track, patient: &str, now: &str, label: &dyn Fn(usize) -> String, notes: &[String]) -> String {
    let date = |d: &str| crate::pretty_date(d);
    let earlier: Vec<String> = track.dates.iter().filter(|d| *d != now).map(|d| date(d)).collect();
    let mut lines = vec![if earlier.is_empty() {
        format!("Lesion measurements, patient {patient}, scan of {}.", date(now))
    } else {
        format!("Lesion follow-up, patient {patient}. Scan of {} compared with {}.", date(now), earlier.join(", "))
    }];

    let s = sums(track);
    let in_sum = |l: &Tracked| s.baseline.as_deref().is_some_and(|b| l.at(b).is_some());
    for lesion in &track.lesions {
        let first = lesion.first_seen();
        let name = label(lesion.id);
        // "not seen" would read as if it wasn't there
        let seen = if lesion.unmeasured() { "measured" } else { "seen" };
        let mut line = match (lesion.at(now), first) {
            (Some(m), Some(f)) if f.date == now && earlier.is_empty() => format!("{name}: {}.", size(m)),
            (Some(m), Some(f)) if f.date == now => format!("{name}: {}, not {seen} on earlier scans.", size(m)),
            // either size can be wrong, and then so is the change
            (Some(m), Some(f)) if m.unclear() || f.unclear() => {
                format!("{name}: {}, was {} on {}. No change given.", size(m), size(f), date(&f.date))
            }
            (Some(m), Some(f)) => format!(
                "{name}: {}, was {} on {} ({}).",
                size(m),
                size(f),
                date(&f.date),
                change(tenth(f.long_axis_mm), tenth(m.long_axis_mm))
            ),
            (None, Some(f)) => format!("{name}: not {seen} on this scan, {} on {}.", size(f), date(&f.date)),
            (_, None) => format!("{name}: not {seen} on any scan."),
        };
        if let Some(hu) = lesion.at(now).and_then(|m| m.mean_hu) {
            line.push_str(&format!(" Average {}", hu_text(hu)));
            if let Some(was) = first.filter(|f| f.date != now).and_then(|f| f.mean_hu) {
                line.push_str(&format!(", was {}", hu_text(was)));
            }
            line.push('.');
        }
        if s.unmeasured.contains(&lesion.id) {
            line.push_str(" Not in the sum: not measured at baseline.");
        } else if first.is_some_and(|f| f.date != now) && !in_sum(lesion) {
            line.push_str(" Not in the sum: first seen after the baseline.");
        }
        lines.push(line);
    }

    let row = |d: &str| s.rows.iter().find(|r| r.date == d);
    if let (Some(baseline), Some(today)) = (s.baseline.as_deref(), row(now)) {
        let title = format!("Sum of long axes, {} at baseline", plural(s.targets));
        let base = row(baseline).and_then(|r| r.mm);
        let base_unclear = row(baseline).is_some_and(|r| r.unclear);
        let note = |unclear: bool| if unclear { " (an edge not clear)" } else { "" };
        // from the numbers as printed, so the arithmetic checks out
        lines.push(match (today.mm.map(tenth), base.map(tenth)) {
            (Some(mm), _) if baseline == now => format!("{title}: {mm:.1} mm{}.", note(today.unclear)),
            (Some(mm), Some(b)) if today.unclear || base_unclear => format!(
                "{title}: {mm:.1} mm{}, baseline {b:.1} mm{} on {}. No change given.",
                note(today.unclear),
                note(base_unclear),
                date(baseline)
            ),
            (Some(mm), Some(b)) => {
                let mut line = format!("{title}: {mm:.1} mm, baseline {b:.1} mm on {} ({}, {:+.1} mm)", date(baseline), change(b, mm), mm - b);
                // the smallest sum before this scan, which progression is measured from
                let nadir = s.rows.iter().filter(|r| r.date != now).filter_map(|r| Some((tenth(r.mm?), &r.date))).min_by(|a, b| a.0.total_cmp(&b.0));
                if s.rows.iter().any(|r| r.date != now && r.mm.is_some() && r.unclear) {
                    line.push_str("; smallest not given, an edge in between is not clear");
                } else if let Some((n, d)) = nadir.filter(|(_, d)| *d != baseline) {
                    line.push_str(&format!("; smallest {n:.1} mm on {} ({}, {:+.1} mm)", date(d), change(n, mm), mm - n));
                }
                line + "."
            }
            _ => format!("{title}: none on this scan, {} of {} measured.", today.seen, s.targets),
        });
    }

    lines.extend(notes.iter().cloned());
    lines.push("Measured by Argus, research software, not for diagnosis. Check each outline before using these numbers.".into());
    lines.join("\n")
}

fn tenth(mm: f64) -> f64 {
    (mm * 10.0).round() / 10.0
}

fn plural(n: usize) -> String {
    format!("{n} lesion{}", if n == 1 { "" } else { "s" })
}

/// Whether a change in long axis is no bigger than both spreads together.
pub fn within(a: &Measurement, b: &Measurement) -> bool {
    let (Some(da), Some(db)) = (a.plus_minus(), b.plus_minus()) else { return false };
    (a.long_axis_mm - b.long_axis_mm).abs() <= da + db
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seen(date: &str, mm: f64) -> Measurement {
        Measurement { date: date.into(), seen: true, long_axis_mm: mm, ..Default::default() }
    }

    fn missing(date: &str) -> Measurement {
        Measurement { date: date.into(), ..Default::default() }
    }

    fn track() -> Track {
        Track {
            dates: vec!["1".into(), "2".into(), "3".into()],
            lesions: vec![
                Tracked { id: 1, measurements: vec![seen("1", 10.0), seen("2", 12.0), seen("3", 20.0)] },
                Tracked { id: 2, measurements: vec![seen("1", 8.0), missing("2"), seen("3", 4.0)] },
                Tracked { id: 3, measurements: vec![missing("1"), seen("2", 5.0), seen("3", 9.0)] },
            ],
        }
    }

    /// Without names or notes.
    fn summary(track: &Track, patient: &str, now: &str) -> String {
        super::summary(track, patient, now, &|id| format!("Lesion {id}"), &[])
    }

    #[test]
    fn summary_uses_names_and_ends_with_the_notes() {
        let label = |id: usize| if id == 1 { "Lesion 1 (liver, segment 4)".to_string() } else { format!("Lesion {id}") };
        let text = super::summary(&track(), "P1", "3", &label, &["Slice thickness differs.".into()]);
        assert!(text.contains("\nLesion 1 (liver, segment 4): 20.0 × 0.0 mm, was 10.0 × 0.0 mm on 1 (+100%)."));
        assert!(text.contains("\nLesion 2: 4.0 × 0.0 mm"));
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[lines.len() - 2], "Slice thickness differs.");
    }

    #[test]
    fn only_baseline_lesions_are_summed() {
        let s = sums(&track());
        assert_eq!(s.baseline.as_deref(), Some("1"));
        assert_eq!(s.targets, 2);
        assert_eq!(s.rows[0].mm, Some(18.0));
        assert_eq!(s.rows[2].mm, Some(24.0));
        assert_eq!(s.later, vec![(3, "2".to_string())]);
    }

    #[test]
    fn a_missing_lesion_leaves_no_sum() {
        let s = sums(&track());
        assert_eq!(s.rows[1], Sum { date: "2".into(), seen: 1, mm: None, unclear: false });
    }

    #[test]
    fn baseline_is_the_first_date_with_anything() {
        let mut t = track();
        for l in &mut t.lesions {
            l.measurements[0].seen = false;
        }
        let s = sums(&t);
        assert_eq!(s.baseline.as_deref(), Some("2"));
        assert_eq!(s.targets, 2);
        // lesion 2 is missing on the new baseline, so it joins later
        assert_eq!(s.later, vec![(2, "3".to_string())]);
    }

    #[test]
    fn summary_compares_with_first_seen_and_baseline() {
        let text = summary(&track(), "P1", "3");
        assert!(text.starts_with("Lesion follow-up, patient P1. Scan of 3 compared with 1, 2."));
        assert!(text.contains("Lesion 1: 20.0 × 0.0 mm, was 10.0 × 0.0 mm on 1 (+100%)."));
        assert!(text.contains("Lesion 3: 9.0 × 0.0 mm, was 5.0 × 0.0 mm on 2 (+80%). Not in the sum"));
        // the smallest sum is the baseline itself, so it isn't repeated
        assert!(text.contains("Sum of long axes, 2 lesions at baseline: 24.0 mm, baseline 18.0 mm on 1 (+33%, +6.0 mm)."));
    }

    #[test]
    fn summary_differences_match_the_printed_sums() {
        let mut t = track();
        t.lesions[0].measurements[0] = seen("1", 12.34);
        t.lesions[0].measurements[2] = seen("3", 19.96);
        // 20.0 + 4.0 - (12.3 + 8.0) reads 3.7, though 23.96 - 20.34 is 3.62
        assert!(summary(&t, "P1", "3").contains("24.0 mm, baseline 20.3 mm on 1 (+18%, +3.7 mm)"));
    }

    #[test]
    fn summary_names_the_smallest_sum() {
        let mut t = track();
        t.lesions[1].measurements[1] = seen("2", 2.0);
        let text = summary(&t, "P1", "3");
        assert!(text.contains("; smallest 14.0 mm on 2 (+71%, +10.0 mm)."));
    }

    #[test]
    fn summary_without_a_sum_says_why() {
        let mut t = track();
        t.lesions[1].measurements[2] = missing("3");
        let text = summary(&t, "P1", "3");
        assert!(text.contains("Lesion 2: not seen on this scan, 8.0 × 0.0 mm on 1."));
        assert!(text.contains("Sum of long axes, 2 lesions at baseline: none on this scan, 1 of 2 measured."));
    }

    #[test]
    fn summary_gives_the_average_hu() {
        let hu = |date: &str, mm: f64, mean_hu: f64| Measurement { mean_hu: Some(mean_hu), ..seen(date, mm) };
        let t = Track {
            dates: vec!["1".into(), "2".into()],
            lesions: vec![
                Tracked { id: 1, measurements: vec![hu("1", 10.0, 61.6), hu("2", 20.0, -0.3)] },
                Tracked { id: 2, measurements: vec![missing("1"), hu("2", 5.0, -45.0)] },
                Tracked { id: 3, measurements: vec![hu("1", 8.0, 30.0), missing("2")] },
            ],
        };
        let text = summary(&t, "P1", "2");
        assert!(text.contains("was 10.0 × 0.0 mm on 1 (+100%). Average 0 HU, was 62 HU."));
        assert!(text.contains("Lesion 2: 5.0 × 0.0 mm, not seen on earlier scans. Average -45 HU."));
        assert!(text.contains("Lesion 3: not seen on this scan, 8.0 × 0.0 mm on 1.\n"));
        // saved before it was measured
        assert!(!summary(&track(), "P1", "3").contains("HU"));
    }

    #[test]
    fn change_is_signed() {
        assert_eq!(change(47.9, 49.5), "+3%");
        assert_eq!(change(20.8, 9.6), "-54%");
    }

    #[test]
    fn reads_the_service_shape() {
        let json = r#"{"dates":["20240101","20250701"],"lesions":[{"id":1,"measurements":[
            {"date":"20240101","seen":false,"reason":"too faint","point":[1,2,3]},
            {"date":"20250701","seen":true,"volume_mm3":6770,"long_axis_mm":25,"short_axis_mm":24.3,"point":[1,2,3],
             "outline":{"slice":4,"edge":[[1,2],[3,4]],"long_axis":[[1,2],[3,4]]},
             "spread":{"low_mm":24.6,"high_mm":25.4,"tries":9,"measured":9}}]}]}"#;
        let t: Track = serde_json::from_str(json).unwrap();
        assert!(!t.lesions[0].measurements[0].seen);
        assert_eq!(t.lesions[0].measurements[1].outline.as_ref().unwrap().slice, 4);
        assert_eq!(t.lesions[0].measurements[1].spread.as_ref().unwrap().high_mm, 25.4);
        // saved before spreads existed
        assert!(t.lesions[0].measurements[0].spread.is_none());
    }

    fn spread(low_mm: f64, high_mm: f64) -> Option<Spread> {
        Some(Spread { low_mm, high_mm, tries: 9, measured: 9, unclear: false })
    }

    #[test]
    fn plus_minus_is_the_further_side() {
        let s = spread(25.0, 25.8).unwrap();
        assert!((s.plus_minus(25.0) - 0.8).abs() < 1e-9);
        assert!((s.plus_minus(25.4) - 0.4).abs() < 1e-9);
    }

    #[test]
    fn a_change_inside_both_spreads_is_noise() {
        let a = Measurement { spread: spread(24.8, 25.2), ..seen("1", 25.0) };
        let b = Measurement { spread: spread(25.1, 25.5), ..seen("2", 25.3) };
        let c = Measurement { spread: spread(25.8, 26.2), ..seen("3", 26.0) };
        assert!(within(&a, &b));
        assert!(!within(&a, &c));
        assert!(!within(&a, &seen("4", 25.0)));
    }

    #[test]
    fn a_small_change_in_a_drawing_is_noise() {
        let drawn = |mm: f64| Measurement { by_hand: true, ..seen("1", mm) };
        assert!(within(&drawn(20.0), &drawn(20.3)));
        assert!(!within(&drawn(20.0), &drawn(24.0)));
        // the bigger it is, the harder to draw exactly
        assert!(within(&drawn(50.0), &drawn(58.0)));
        assert!(!within(&drawn(50.0), &drawn(59.0)));
        // 8% of a small one would be less than a pixel
        assert!(within(&drawn(8.0), &drawn(9.9)));
        assert!(!within(&drawn(8.0), &drawn(10.1)));
        // against one argus measured
        let measured = Measurement { spread: spread(20.0, 20.8), ..seen("2", 20.4) };
        assert!(within(&drawn(19.5), &measured));
        assert!(!within(&drawn(18.0), &measured));
    }

    #[test]
    fn no_change_is_given_for_an_unclear_size() {
        let unsure = |date: &str, mm: f64| Measurement { spread: Some(Spread { unclear: true, ..spread(mm, mm).unwrap() }), ..seen(date, mm) };
        let mut t = track();
        t.lesions[0].measurements = vec![unsure("1", 43.6), seen("2", 12.0), unsure("3", 41.8)];
        let text = summary(&t, "P1", "3");
        assert!(text.contains("was 43.6 × 0.0 mm (edge not clear, check the outline) on 1. No change given."));
        assert!(text.contains("at baseline: 45.8 mm (an edge not clear), baseline 51.6 mm (an edge not clear) on 1. No change given."));
        // lesion 2 is clear, so it still has one
        assert!(text.contains("Lesion 2: 4.0 × 0.0 mm, was 8.0 × 0.0 mm on 1 (-50%)."));

        // only the scan in between
        t.lesions[0].measurements = vec![seen("1", 10.0), unsure("2", 5.0), seen("3", 20.0)];
        t.lesions[1].measurements[1] = seen("2", 2.0);
        assert_eq!(sums(&t).rows.iter().map(|r| r.unclear).collect::<Vec<_>>(), [false, true, false]);
        assert!(summary(&t, "P1", "3").contains("baseline 18.0 mm on 1 (+33%, +6.0 mm); smallest not given, an edge in between is not clear."));
    }

    #[test]
    fn an_unclear_edge_is_said_in_the_report() {
        let unsure = Measurement { spread: Some(Spread { unclear: true, ..spread(41.0, 43.0).unwrap() }), ..seen("1", 41.6) };
        assert_eq!(size(&unsure), "41.6 × 0.0 mm (edge not clear, check the outline)");
        assert_eq!(size(&seen("1", 41.6)), "41.6 × 0.0 mm");
        // saved before this was known
        let old: Spread = serde_json::from_str(r#"{"low_mm":1,"high_mm":2,"tries":9,"measured":9}"#).unwrap();
        assert!(!old.unclear);
    }

    #[test]
    fn a_lesion_argus_could_not_measure_is_not_called_unseen() {
        let unmeasured = |date: &str| Measurement { unmeasured: true, ..missing(date) };
        let by_hand = |date: &str, mm: f64| Measurement { by_hand: true, ..seen(date, mm) };
        let mut t = track();

        // drawn on this scan only
        t.lesions[1].measurements = vec![unmeasured("1"), unmeasured("2"), by_hand("3", 4.0)];
        let text = summary(&t, "P1", "3");
        assert!(text.contains("Lesion 2: 4.0 × 0.0 mm (drawn by hand), not measured on earlier scans. Not in the sum: not measured at baseline."));
        assert!(text.contains("Sum of long axes, 1 lesion at baseline: 20.0 mm, baseline 10.0 mm on 1"));
        let s = sums(&t);
        assert_eq!((s.unmeasured, s.later), (vec![2], vec![(3, "2".to_string())]));

        // and at the baseline, so it counts
        t.lesions[1].measurements[0] = by_hand("1", 8.0);
        let text = summary(&t, "P1", "3");
        assert!(text.contains("Lesion 2: 4.0 × 0.0 mm (drawn by hand), was 8.0 × 0.0 mm (drawn by hand) on 1 (-50%).\n"));
        assert!(text.contains("Sum of long axes, 2 lesions at baseline: 24.0 mm, baseline 18.0 mm on 1"));
        assert!(sums(&t).unmeasured.is_empty());

        // the drawings removed again
        t.lesions[1].measurements = vec![unmeasured("1"), unmeasured("2"), unmeasured("3")];
        assert!(summary(&t, "P1", "3").contains("Lesion 2: not measured on any scan. Not in the sum"));
    }

    #[test]
    fn a_size_drawn_by_hand_is_said_in_the_report() {
        let mut t = track();
        t.lesions[0].measurements[2].by_hand = true;
        let text = summary(&t, "P1", "3");
        assert!(text.contains("Lesion 1: 20.0 × 0.0 mm (drawn by hand), was 10.0 × 0.0 mm on 1 (+100%)."));
        // saved before there were drawings
        let old: Measurement = serde_json::from_str(r#"{"date": "1", "seen": true}"#).unwrap();
        assert!(!old.by_hand && old.own.is_none());
    }
}
