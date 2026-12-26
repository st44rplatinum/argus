//! Each patient's lesions, rulers and last tracking result, kept between
//! sessions in %LOCALAPPDATA%\Argus\patients.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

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

/// A distance on one slice of the current scan, in image pixels as shown.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ruler {
    pub slice: usize,
    pub a: [f32; 2],
    pub b: [f32; 2],
    pub mm: f64,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Saved {
    pub lesions: Vec<Lesion>,
    #[serde(default)]
    pub rulers: Vec<Ruler>,
    /// the patient's scans when this was saved, the current one first. Points
    /// and rulers are on that one, the result holds for all of them.
    #[serde(default)]
    pub series: Vec<String>,
    #[serde(default)]
    pub track: Option<Track>,
    /// numbers of the lesions Argus could not find when it moved them here
    #[serde(default)]
    pub lost: Vec<usize>,
}

fn folder() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("Argus").join("patients"))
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
    serde_json::from_slice(&fs::read(file(folder, patient)).ok()?).ok()
}

pub fn save(patient: &str, saved: &Saved) -> Result<()> {
    save_in(&folder().context("no LOCALAPPDATA folder")?, patient, saved)
}

pub fn load(patient: &str) -> Option<Saved> {
    load_in(&folder()?, patient)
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
            rulers: vec![Ruler { slice: 4, a: [1.0, 2.0], b: [3.0, 4.0], mm: 5.5 }],
            series: vec!["1.2".into()],
            track: None,
            lost: vec![],
        };
        save_in(&folder, "TL/s0012", &saved).unwrap();
        let back = load_in(&folder, "TL/s0012").unwrap();
        assert_eq!((back.lesions, back.rulers, back.series), (saved.lesions, saved.rulers, saved.series));
        assert!(load_in(&folder, "someone else").is_none());
        let _ = fs::remove_dir_all(folder);
    }

    #[test]
    fn lesions_saved_before_names_still_open() {
        let saved: Saved = serde_json::from_str(r#"{"lesions": [{"id": 2, "point": [1.0, 2.0, 3.0]}]}"#).unwrap();
        assert_eq!(label(&saved.lesions, 2), "Lesion 2");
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
