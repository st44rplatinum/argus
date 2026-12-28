//! Each patient's lesions, rulers and last tracking result, kept between
//! sessions in %LOCALAPPDATA%\Argus\patients, or on a Mac in
//! ~/Library/Application Support/Argus/patients.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::hand::Drawn;
use crate::service::Scan;
use crate::timeline::Track;

/// A marked lesion. The number stays when another lesion is deleted, so it
/// still matches what was written about it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Lesion {
    pub id: usize,
    /// where it is, as the doctor typed it: "liver, segment 4"
    #[serde(default)]
    pub name: String,
    /// mm in the current scan
    pub point: [f64; 3],
}

/// "Lesion 3 (liver, segment 4)", or "Lesion 3" while it has no name. The
/// number stays, because it is what the images show, and two lesions can sit
/// in the same segment.
pub fn label(lesions: &[Lesion], id: usize) -> String {
    let name = lesions.iter().find(|l| l.id == id).map_or("", |l| l.name.as_str());
    let name = name.split_whitespace().collect::<Vec<_>>().join(" ");
    if name.is_empty() { format!("Lesion {id}") } else { format!("Lesion {id} ({name})") }
}

/// A distance on one slice of a scan, in image pixels as shown.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ruler {
    /// the series it is on
    #[serde(default)]
    pub scan: String,
    pub slice: usize,
    pub a: [f32; 2],
    pub b: [f32; 2],
    pub mm: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Saved {
    pub lesions: Vec<Lesion>,
    #[serde(default)]
    pub rulers: Vec<Ruler>,
    /// outlines drawn by hand, each saying which scan it is on
    #[serde(default)]
    pub drawn: Vec<Drawn>,
    /// the patient's scans when this was saved, the current one first. Points
    /// are on that one, the result holds for all of them.
    #[serde(default)]
    pub series: Vec<String>,
    #[serde(default)]
    pub track: Option<Track>,
    /// numbers of the lesions Argus could not find when it moved them here
    #[serde(default)]
    pub lost: Vec<usize>,
    /// the same before Argus moved the lesions here, while nothing was changed
    /// since. its rulers and drawings are with the others.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<Box<Saved>>,
}

fn folder() -> Option<PathBuf> {
    let data = if cfg!(target_os = "macos") {
        PathBuf::from(std::env::var_os("HOME")?).join("Library/Application Support")
    } else {
        PathBuf::from(std::env::var_os("LOCALAPPDATA")?)
    };
    Some(data.join("Argus").join("patients"))
}

fn file(folder: &Path, patient: &str) -> PathBuf {
    let safe: String = patient.chars().map(|c| if c.is_ascii_alphanumeric() || "-_.".contains(c) { c } else { '_' }).collect();
    folder.join(format!("{safe}.json"))
}

pub fn save_in(folder: &Path, patient: &str, saved: &Saved) -> Result<()> {
    fs::create_dir_all(folder)?;
    let path = file(folder, patient);
    // written aside first, so a crash mid-write leaves the old file whole
    let partial = path.with_extension("json.partial");
    fs::write(&partial, serde_json::to_vec(saved)?)?;
    fs::rename(&partial, &path)?;
    Ok(())
}

pub fn load_in(folder: &Path, patient: &str) -> Option<Saved> {
    let mut saved: Saved = serde_json::from_slice(&fs::read(file(folder, patient)).ok()?).ok()?;
    // rulers used to be only on the current scan, and didn't say so
    let current = saved.series.first().cloned().unwrap_or_default();
    for ruler in saved.rulers.iter_mut().filter(|r| r.scan.is_empty()) {
        ruler.scan = current.clone();
    }
    Some(saved)
}

pub fn save(patient: &str, saved: &Saved) -> Result<()> {
    save_in(&folder().context("no folder to save in")?, patient, saved)
}

pub fn load(patient: &str) -> Option<Saved> {
    load_in(&folder()?, patient)
}

impl Saved {
    /// what to go on from when another series of the newest visit is picked.
    /// that is how it was before Argus moved the lesions, so looking at another
    /// series and going back leaves them exactly where they were marked.
    pub fn picked(mut self, pick: Option<&str>, newest: &[Scan]) -> Self {
        let current = self.series.first().map(String::as_str);
        let here = newest.iter().any(|s| Some(s.series_uid.as_str()) == current);
        if pick.is_none() || pick == current || !here {
            return self;
        }
        match self.before.take() {
            Some(before) => {
                let before = *before;
                Saved { rulers: self.rulers, drawn: self.drawn, ..before }
            }
            None => self,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lesions_not_found_are_remembered() {
        let saved: Saved = serde_json::from_str(r#"{"lesions": [], "lost": [2]}"#).unwrap();
        assert_eq!(saved.lost, [2]);
        let older: Saved = serde_json::from_str(r#"{"lesions": []}"#).unwrap();
        assert!(older.lost.is_empty());
    }

    #[test]
    fn a_patient_comes_back_as_saved() {
        let folder = std::env::temp_dir().join(format!("argus-store-{}", std::process::id()));
        let saved = Saved {
            lesions: vec![Lesion { id: 3, name: "ήπαρ, τμήμα 4".into(), point: [1.0, 2.0, 3.0] }],
            rulers: vec![Ruler { scan: "1.1".into(), slice: 4, a: [1.0, 2.0], b: [3.0, 4.0], mm: 5.5 }],
            drawn: vec![],
            series: vec!["1.2".into()],
            track: None,
            lost: vec![],
            before: None,
        };
        save_in(&folder, "TL/s0012", &saved).unwrap();
        let back = load_in(&folder, "TL/s0012").unwrap();
        assert_eq!((back.lesions, back.rulers, back.series), (saved.lesions, saved.rulers, saved.series));
        assert!(load_in(&folder, "someone else").is_none());
        let _ = fs::remove_dir_all(folder);
    }

    #[test]
    fn older_rulers_are_on_the_current_scan_of_then() {
        let folder = std::env::temp_dir().join(format!("argus-rulers-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        let old = r#"{"lesions": [], "rulers": [{"slice": 4, "a": [1, 2], "b": [3, 4], "mm": 5.5}], "series": ["2.2", "2.1"]}"#;
        fs::write(file(&folder, "P1"), old).unwrap();
        assert_eq!(load_in(&folder, "P1").unwrap().rulers[0].scan, "2.2");
        let _ = fs::remove_dir_all(folder);
    }

    #[test]
    fn another_series_starts_from_where_the_lesions_were_marked() {
        let newest: Vec<Scan> = serde_json::from_str(
            r#"[{"patient_id": "P1", "study_date": "2", "study_uid": "2", "series_uid": "portal", "slices": 300},
                {"patient_id": "P1", "study_date": "2", "study_uid": "2", "series_uid": "arterial", "slices": 300}]"#,
        )
        .unwrap();
        // marked on the portal one, then moved to the arterial one, and a ruler drawn there
        let saved: Saved = serde_json::from_str(
            r#"{"lesions": [{"id": 1, "point": [9, 9, 9]}], "series": ["arterial", "old"],
                "rulers": [{"scan": "arterial", "slice": 4, "a": [1, 2], "b": [3, 4], "mm": 5.5}],
                "drawn": [{"lesion": 1, "scan": "arterial", "slice": 4, "points": [[1, 2], [1, 9], [8, 5]],
                           "measured": {"date": "2", "seen": true, "by_hand": true, "long_axis_mm": 6.5}}],
                "before": {"lesions": [{"id": 1, "point": [1, 2, 3]}], "series": ["portal", "old"]}}"#,
        )
        .unwrap();
        for pick in ["portal", "another"] {
            let back = saved.clone().picked(Some(pick), &newest);
            assert_eq!((back.lesions[0].point, back.series[0].as_str()), ([1.0, 2.0, 3.0], "portal"));
            assert_eq!(back.rulers.len(), 1, "rulers are never lost");
            assert_eq!(back.drawn[0].measured.long_axis_mm, 6.5, "nor are drawings");
        }
        // opened as it was, or with a newer visit: where they are now
        for (pick, newest) in [(None, &newest[..]), (Some("arterial"), &newest[..]), (Some("newer"), &newest[..0])] {
            assert_eq!(saved.clone().picked(pick, newest).lesions[0].point, [9.0; 3]);
        }
    }

    #[test]
    fn lesions_saved_before_names_still_open() {
        let saved: Saved = serde_json::from_str(r#"{"lesions": [{"id": 2, "point": [1.0, 2.0, 3.0]}]}"#).unwrap();
        assert_eq!(label(&saved.lesions, 2), "Lesion 2");
        assert!(saved.drawn.is_empty(), "nor were there drawings");
    }

    #[test]
    fn a_name_goes_with_the_number() {
        let named = |id, name: &str| Lesion { id, name: name.into(), point: [0.0; 3] };
        let lesions = [named(1, " liver,  segment 4 "), named(3, "   ")];
        assert_eq!(label(&lesions, 1), "Lesion 1 (liver, segment 4)");
        assert_eq!(label(&lesions, 3), "Lesion 3");
        assert_eq!(label(&lesions, 7), "Lesion 7");
    }
}
