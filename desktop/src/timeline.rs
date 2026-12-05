//! A tracking result, and the sum of long axes the way Timeline.tsx does it.

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Track {
    pub dates: Vec<String>,
    pub lesions: Vec<Tracked>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Tracked {
    pub id: usize,
    pub measurements: Vec<Measurement>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Measurement {
    pub date: String,
    pub seen: bool,
    #[serde(default)]
    pub volume_mm3: f64,
    #[serde(default)]
    pub long_axis_mm: f64,
    #[serde(default)]
    pub short_axis_mm: f64,
    #[serde(default)]
    pub reason: String,
    /// where it was looked for, mm in that scan
    pub point: Option<[f64; 3]>,
    pub outline: Option<Outline>,
}

/// What grew, in that scan's own voxels.
#[derive(Debug, Clone, Deserialize)]
pub struct Outline {
    pub slice: usize,
    pub edge: Vec<[usize; 2]>,
    pub long_axis: Vec<[usize; 2]>,
}

impl Tracked {
    pub fn at(&self, date: &str) -> Option<&Measurement> {
        self.measurements.iter().find(|m| m.date == date && m.seen)
    }

    pub fn first_seen(&self) -> Option<&Measurement> {
        self.measurements.iter().find(|m| m.seen)
    }
}

pub fn change(from: f64, to: f64) -> String {
    format!("{:+.0}%", (to - from) / from * 100.0)
}

#[derive(Debug, PartialEq)]
pub struct Sum {
    pub date: String,
    pub seen: usize,
    /// None when a lesion of the baseline is missing that day
    pub mm: Option<f64>,
}

#[derive(Debug, PartialEq)]
pub struct Sums {
    pub baseline: Option<String>,
    pub targets: usize,
    pub rows: Vec<Sum>,
    /// lesions first seen after the baseline: (id, date)
    pub later: Vec<(usize, String)>,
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
            Sum { date: date.clone(), seen: seen.len(), mm: complete.then(|| seen.iter().map(|m| m.long_axis_mm).sum()) }
        })
        .collect();
    let later = track
        .lesions
        .iter()
        .filter(|l| !targets.iter().any(|t| t.id == l.id))
        .filter_map(|l| l.first_seen().map(|m| (l.id, m.date.clone())))
        .collect();
    Sums { baseline, targets: targets.len(), rows, later }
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
        assert_eq!(s.rows[1], Sum { date: "2".into(), seen: 1, mm: None });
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
    fn change_is_signed() {
        assert_eq!(change(47.9, 49.5), "+3%");
        assert_eq!(change(20.8, 9.6), "-54%");
    }

    #[test]
    fn reads_the_service_shape() {
        let json = r#"{"dates":["20240101","20250701"],"lesions":[{"id":1,"measurements":[
            {"date":"20240101","seen":false,"reason":"too faint","point":[1,2,3]},
            {"date":"20250701","seen":true,"volume_mm3":6770,"long_axis_mm":25,"short_axis_mm":24.3,"point":[1,2,3],
             "outline":{"slice":4,"edge":[[1,2],[3,4]],"long_axis":[[1,2],[3,4]]}}]}]}"#;
        let t: Track = serde_json::from_str(json).unwrap();
        assert!(!t.lesions[0].measurements[0].seen);
        assert_eq!(t.lesions[0].measurements[1].outline.as_ref().unwrap().slice, 4);
    }
}
