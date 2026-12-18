//! What an import brought in, in a sentence.

use std::collections::BTreeMap;

use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct Imported {
    pub files: usize,
    pub patients: Vec<Patient>,
    pub skipped: BTreeMap<String, usize>,
}

#[derive(Debug, Deserialize)]
pub struct Patient {
    pub pseudonym: String,
    pub new: bool,
    pub series: usize,
    pub images: usize,
}

pub fn text(imported: &Imported) -> String {
    let said = match imported.patients.as_slice() {
        [] if imported.files == 0 => "That folder has no files.".to_string(),
        [] => "No CT slices in that folder.".to_string(),
        [p] => {
            let scans = format!("{} ({} images)", crate::plural(p.series, "scan"), p.images);
            if p.new {
                format!("Imported {scans} as {}, a new patient.", p.pseudonym)
            } else {
                format!("Imported {scans} into {}.", p.pseudonym)
            }
        }
        many => {
            let names: Vec<String> = many
                .iter()
                .map(|p| format!("{}{}", p.pseudonym, if p.new { " (new)" } else { "" }))
                .collect();
            format!("Imported {} patients: {}.", many.len(), names.join(", "))
        }
    };
    if imported.skipped.is_empty() {
        return said;
    }
    let left: Vec<String> = imported.skipped.iter().map(|(why, n)| format!("{why} {n}")).collect();
    format!("{said} Left out: {}.", left.join(", "))
}

pub fn stage(stage: &str) -> String {
    match stage {
        "queued" => "Waiting for another job to finish…".into(),
        "starting" | "running" => "Importing…".into(),
        other => format!("Importing: {other}…"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(json: &str) -> Imported {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn one_new_patient() {
        let imported = read(r#"{"files": 384, "patients": [{"pseudonym": "ANON-3FA2C1", "new": true, "series": 2, "images": 380}],
            "skipped": {"scout": 2, "screen capture": 1, "not DICOM": 1}}"#);
        assert_eq!(
            text(&imported),
            "Imported 2 scans (380 images) as ANON-3FA2C1, a new patient. Left out: not DICOM 1, scout 2, screen capture 1."
        );
    }

    #[test]
    fn a_follow_up_goes_into_the_patient() {
        let imported = read(r#"{"files": 90, "patients": [{"pseudonym": "ANON-3FA2C1", "new": false, "series": 1, "images": 90}], "skipped": {}}"#);
        assert_eq!(text(&imported), "Imported 1 scan (90 images) into ANON-3FA2C1.");
    }

    #[test]
    fn several_patients_and_nothing_found() {
        let several = read(r#"{"files": 9, "patients": [{"pseudonym": "ANON-A", "new": true, "series": 1, "images": 4},
            {"pseudonym": "ANON-B", "new": false, "series": 1, "images": 5}], "skipped": {}}"#);
        assert_eq!(text(&several), "Imported 2 patients: ANON-A (new), ANON-B.");
        let none = read(r#"{"files": 3, "patients": [], "skipped": {"not DICOM": 3}}"#);
        assert_eq!(text(&none), "No CT slices in that folder. Left out: not DICOM 3.");
        let empty = read(r#"{"files": 0, "patients": [], "skipped": {}}"#);
        assert_eq!(text(&empty), "That folder has no files.");
    }
}
