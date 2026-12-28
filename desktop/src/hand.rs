//! outlines the doctor drew around lesions, each on one slice of one scan

use serde::{Deserialize, Serialize};

use crate::service::Scan;
use crate::timeline::{Measurement, Track};
use crate::volume::Geometry;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Drawn {
    /// the lesion's number
    pub lesion: usize,
    /// the series it is on
    pub scan: String,
    pub slice: usize,
    /// (row, column), in the order they were drawn
    pub points: Vec<[f64; 2]>,
    /// what is inside it
    pub measured: Measurement,
}

/// add where the mouse is now, unless that is under half a pixel from the last point
pub fn add(points: &mut Vec<[f64; 2]>, point: [f64; 2]) {
    if let Some(last) = points.last() {
        let dr = point[0] - last[0];
        let dc = point[1] - last[1];

        if dr * dr + dc * dc < 0.25 {
            return;
        }
    }

    points.push(point);
}

/// how many pixels it goes around, to tell a drawing from a click
pub fn area(points: &[[f64; 2]]) -> f64 {
    if points.len() < 3 {
        return 0.0;
    }

    let mut sum = 0.0;
    for i in 0..points.len() {
        let j = (i + 1) % points.len();

        sum += points[i][0] * points[j][1] - points[j][0] * points[i][1];
    }

    sum.abs() / 2.0
}

/// keep a drawing. an older one of the same lesion on the same scan goes
pub fn keep(all: &mut Vec<Drawn>, new: Drawn) {
    all.retain(|old| {
        old.lesion != new.lesion || old.scan != new.scan
    });

    all.push(new);
}

/// the drawing of a lesion on a scan
pub fn find<'a>(
    all: &'a [Drawn],
    lesion: usize,
    scan: &str,
) -> Option<&'a Drawn> {
    all.iter().find(|drawing| {
        drawing.lesion == lesion && drawing.scan == scan
    })
}

/// where the mouse is on the image as shown, as a stored (row, column). whole
/// numbers are pixel centres
pub fn stored(geometry: &Geometry, x: f32, y: f32) -> [f64; 2] {
    let (row, column) = geometry.flip(y as f64 - 0.5, x as f64 - 0.5);
    [row, column]
}

/// the way back: the points as a line on the image as shown
pub fn line(geometry: &Geometry, points: &[[f64; 2]]) -> String {
    let steps = points.iter().enumerate().map(|(i, [row, column])| {
        let (y, x) = geometry.flip(*row, *column);
        format!("{} {:.2} {:.2}", if i == 0 { "M" } else { "L" }, x + 0.5, y + 0.5)
    });
    steps.collect::<Vec<_>>().join(" ")
}

/// put each drawing in the place of what argus measured on that scan. that is
/// kept inside it, and comes back once the drawing is gone. `scans` has one
/// for each visit
pub fn apply(track: &mut Track, all: &[Drawn], scans: &[Scan]) {
    for lesion in &mut track.lesions {
        for m in &mut lesion.measurements {
            if let Some(own) = m.own.take() {
                *m = *own;
            }
            let scan = scans.iter().find(|s| s.study_date == m.date);
            if let Some(drawing) = scan.and_then(|s| find(all, lesion.id, &s.series_uid)) {
                let own = std::mem::take(m);
                *m = Measurement { point: own.point, own: Some(Box::new(own)), ..drawing.measured.clone() };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::Tracked;

    #[test]
    fn a_still_mouse_adds_nothing() {
        let mut points = vec![];
        for p in [[1.0, 1.0], [1.2, 1.1], [1.6, 1.0]] {
            add(&mut points, p);
        }
        assert_eq!(points, [[1.0, 1.0], [1.6, 1.0]]);
    }

    #[test]
    fn the_area_is_the_same_both_ways_round() {
        let mut square = vec![
            [1.5, 1.5],
            [1.5, 6.5],
            [5.5, 6.5],
            [5.5, 1.5],
        ];
        assert_eq!(area(&square), 20.0);
        square.reverse();
        assert_eq!(area(&square), 20.0);
        assert_eq!(area(&square[..2]), 0.0);
    }

    #[test]
    fn a_new_drawing_replaces_only_its_own() {
        let drawn = |lesion, scan: &str, slice| Drawn {
            lesion,
            scan: scan.into(),
            slice,
            points: vec![],
            measured: Measurement::default(),
        };

        let mut all = vec![
            drawn(1, "now", 4),
            drawn(1, "earlier", 4),
            drawn(2, "now", 4),
        ];

        keep(&mut all, drawn(1, "now", 9));

        assert_eq!(all.len(), 3);
        assert_eq!(find(&all, 1, "now").unwrap().slice, 9);
        assert_eq!(find(&all, 1, "earlier").unwrap().slice, 4);
        assert!(find(&all, 3, "now").is_none());
    }

    #[test]
    fn the_line_stays_under_the_mouse() {
        // stored upright, then stored turned and shown the right way round
        for (orientation, first) in [([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [2.0, 3.0]), ([-1.0, 0.0, 0.0, 0.0, -1.0, 0.0], [17.0, 26.0])] {
            let g = Geometry { shape: [3, 20, 30], spacing: [1.0; 3], origin: [0.0; 3], orientation };
            // the middle of the fourth pixel of the third row
            let points = [stored(&g, 3.5, 2.5), stored(&g, 7.0, 4.25)];
            assert_eq!(points[0], first);
            assert_eq!(line(&g, &points), "M 3.50 2.50 L 7.00 4.25");
        }
    }

    #[test]
    fn a_drawing_goes_into_the_timeline_and_out_again() {
        let scan = |date: &str, uid: &str| -> Scan {
            serde_json::from_str(&format!(
                r#"{{"patient_id": "P1", "study_date": "{date}", "study_uid": "1", "series_uid": "{uid}", "slices": 300}}"#
            ))
            .unwrap()
        };
        let scans = [scan("2", "now"), scan("1", "earlier")];
        let own = |date: &str, mm: f64| Measurement {
            date: date.into(),
            seen: true,
            long_axis_mm: mm,
            point: Some([1.0, 2.0, 3.0]),
            ..Default::default()
        };
        let mut track = Track {
            dates: vec!["1".into(), "2".into()],
            lesions: vec![Tracked { id: 1, measurements: vec![own("1", 10.0), own("2", 40.0)] }],
        };
        let mut all = vec![Drawn {
            lesion: 1,
            scan: "now".into(),
            slice: 4,
            points: vec![],
            measured: Measurement { by_hand: true, point: None, ..own("2", 12.0) },
        }];

        // twice, because it runs after every change
        for _ in 0..2 {
            apply(&mut track, &all, &scans);
            let rows = &track.lesions[0].measurements;
            assert_eq!((rows[0].long_axis_mm, rows[0].by_hand), (10.0, false));
            assert_eq!((rows[1].long_axis_mm, rows[1].by_hand), (12.0, true));
            // the ring stays where the lesion was looked for
            assert_eq!(rows[1].point, Some([1.0, 2.0, 3.0]));
        }

        all.clear();
        apply(&mut track, &all, &scans);
        let now = &track.lesions[0].measurements[1];
        assert_eq!((now.long_axis_mm, now.by_hand, now.own.is_none()), (40.0, false, true));
    }
}
