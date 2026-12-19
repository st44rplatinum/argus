//! Each patient's lesions, rulers and last tracking result, kept between
//! sessions in %LOCALAPPDATA%\Argus\patients, or on a Mac in
//! ~/Library/Application Support/Argus/patients.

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
    /// mm in the current scan
    pub point: [f64; 3],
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
    /// the patient's scans when this was saved; rulers and the result only
    /// hold for those
    #[serde(default)]
    pub series: Vec<String>,
    #[serde(default)]
    pub track: Option<Track>,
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
    serde_json::from_slice(&fs::read(file(folder, patient)).ok()?).ok()
}

pub fn save(patient: &str, saved: &Saved) -> Result<()> {
    save_in(&folder().context("no folder to save in")?, patient, saved)
}

pub fn load(patient: &str) -> Option<Saved> {
    load_in(&folder()?, patient)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_patient_comes_back_as_saved() {
        let folder = std::env::temp_dir().join(format!("argus-store-{}", std::process::id()));
        let saved = Saved {
            lesions: vec![Lesion { id: 3, point: [1.0, 2.0, 3.0] }],
            rulers: vec![Ruler { slice: 4, a: [1.0, 2.0], b: [3.0, 4.0], mm: 5.5 }],
            series: vec!["1.2".into()],
            track: None,
        };
        save_in(&folder, "TL/s0012", &saved).unwrap();
        let back = load_in(&folder, "TL/s0012").unwrap();
        assert_eq!((back.lesions, back.rulers, back.series), (saved.lesions, saved.rulers, saved.series));
        assert!(load_in(&folder, "someone else").is_none());
        let _ = fs::remove_dir_all(folder);
    }
}
