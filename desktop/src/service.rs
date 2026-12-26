//! Talks to the Python service.

use std::io::Read;
use std::path::Path;
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::dose::Dose;
use crate::import::Imported;
use crate::timeline::{Measurement, Outline, Spread, Track};
use crate::volume::{Geometry, Volume};

const SERVICE: &str = "http://127.0.0.1:8000";

#[derive(Debug, Clone, Deserialize)]
pub struct Scan {
    pub patient_id: String,
    pub study_date: String,
    pub study_uid: String,
    pub series_uid: String,
    pub slices: usize,
    /// None when the scan doesn't say
    #[serde(default)]
    pub thickness_mm: Option<f64>,
    /// contrast phase, empty when not known
    #[serde(default)]
    pub phase: String,
    /// None when the scan doesn't say. only axial ones can be shown
    #[serde(default)]
    pub axial: Option<bool>,
    /// how the images were made: "B30f" is soft, "B70f" sharp
    #[serde(default)]
    pub kernel: String,
}

#[derive(Debug, Deserialize)]
struct Job {
    id: String,
    status: String,
    stage: Option<String>,
    result: Option<Value>,
    error: Option<String>,
}

fn get(path: &str) -> ureq::Request {
    // a scan read from a cold disk can take 20 s
    ureq::get(&format!("{SERVICE}{path}")).timeout(Duration::from_secs(120))
}

pub fn scans() -> Result<Vec<Scan>> {
    let body = get("/scans").call()?.into_string()?;
    Ok(serde_json::from_str(&body)?)
}

pub fn volume(study_uid: &str, series_uid: &str) -> Result<Volume> {
    let response = get("/volume")
        .query("study_uid", study_uid)
        .query("series_uid", series_uid)
        .call()?;

    let header = response.header("X-Geometry").context("no geometry")?;
    let geometry: Geometry = serde_json::from_str(header)?;

    let mut bytes = Vec::new();
    response.into_reader().read_to_end(&mut bytes)?;
    Volume::from_bytes(geometry, &bytes)
}

/// mm from the GTV to the CTV, then from the CTV to the PTV, each to the
/// right, left, front, back, head and feet.
pub type Margins = [[f64; 6]; 2];

/// One lesion measured in one scan, as Track would, and grown by margins.
#[derive(Debug, Clone, Deserialize)]
pub struct Measured {
    pub long_axis_mm: f64,
    pub short_axis_mm: f64,
    pub mean_hu: Option<f64>,
    pub outline: Option<Outline>,
    #[serde(default)]
    pub contours: Vec<Contour>,
    pub spread: Option<Spread>,
    /// the margins asked for, set here, not by the service
    #[serde(skip)]
    pub margins_mm: Margins,
}

/// One ring on one slice: "GTV" is the lesion itself, then "CTV" and "PTV".
#[derive(Debug, Clone, Deserialize)]
pub struct Contour {
    pub ring: String,
    pub slice: usize,
    pub edge: Vec<[usize; 2]>,
}

pub fn measure(scan: &Scan, point: [f64; 3], margins_mm: Margins) -> Result<Measured> {
    let request = json!({
        "study_uid": scan.study_uid,
        "series_uid": scan.series_uid,
        "point": point,
        "margins_mm": margins_mm,
    });
    let mut measured = ask("/measure", request)?;
    measured.margins_mm = margins_mm;
    Ok(measured)
}

/// what is inside an outline drawn on one slice, its points (row, column)
pub fn measure_drawn(scan: &Scan, slice: usize, points: &[[f64; 2]]) -> Result<Measurement> {
    let request = json!({
        "study_uid": scan.study_uid,
        "series_uid": scan.series_uid,
        "slice": slice,
        "points": points,
    });
    let found = ask("/measure-hand", request)?;
    Ok(Measurement {
        date: scan.study_date.clone(),
        seen: true,
        by_hand: true,
        long_axis_mm: found.long_axis_mm,
        short_axis_mm: found.short_axis_mm,
        mean_hu: found.mean_hu,
        outline: found.outline,
        ..Default::default()
    })
}

fn ask(path: &str, request: Value) -> Result<Measured> {
    let response = ureq::post(&format!("{SERVICE}{path}"))
        .timeout(Duration::from_secs(120))
        .set("Content-Type", "application/json")
        .send_string(&request.to_string());
    match response {
        Ok(response) => Ok(serde_json::from_str(&response.into_string()?)?),
        // the service says why: air, too faint, outside the scan
        Err(ureq::Error::Status(_, response)) => {
            let body: Value = serde_json::from_str(&response.into_string()?).unwrap_or_default();
            bail!("{}", body["detail"].as_str().unwrap_or("could not measure here"))
        }
        Err(e) => Err(e.into()),
    }
}

/// Submit a job and wait for it, telling `stage` what it is doing.
fn run_job(request: Value, stage: impl FnMut(&str)) -> Result<Value> {
    run_at("/jobs", request, stage)
}

/// Anonymise and store the CT slices in a folder.
pub fn import(folder: &Path, stage: impl FnMut(&str)) -> Result<Imported> {
    Ok(serde_json::from_value(run_at("/import", json!({"folder": folder}), stage)?)?)
}

fn run_at(path: &str, request: Value, mut stage: impl FnMut(&str)) -> Result<Value> {
    let body = ureq::post(&format!("{SERVICE}{path}"))
        .timeout(Duration::from_secs(30))
        .set("Content-Type", "application/json")
        .send_string(&request.to_string())?
        .into_string()?;
    let mut job: Job = serde_json::from_str(&body)?;

    loop {
        match job.status.as_str() {
            "done" => return job.result.context("job finished without a result"),
            "failed" => {
                // the last line of the traceback is the message
                let error = job.error.unwrap_or_default();
                bail!("{}", error.lines().filter(|l| !l.trim().is_empty()).last().unwrap_or("job failed"))
            }
            "cancelled" => bail!("job was cancelled"),
            "queued" => stage("queued"),
            _ => stage(job.stage.as_deref().unwrap_or("starting")),
        }
        thread::sleep(Duration::from_secs(1));
        job = serde_json::from_str(&get(&format!("/jobs/{}", job.id)).call()?.into_string()?)?;
    }
}

/// Register `prior` onto `current`. Returns the aligned copy's series UID,
/// stored in the current study on the current scan's grid.
pub fn register(current: &Scan, prior: &Scan, stage: impl FnMut(&str)) -> Result<String> {
    let request = json!({
        "model": "register",
        "study_uid": current.study_uid,
        "series_uid": current.series_uid,
        "prior_study_uid": prior.study_uid,
        "prior_series_uid": prior.series_uid,
        "prior_study_date": crate::pretty_date(&prior.study_date),
    });
    let result = run_job(request, stage)?;
    Ok(result["registered_series_uid"].as_str().context("no aligned series in the result")?.to_string())
}

/// Where a lesion marked on an earlier scan is on the current one.
#[derive(Debug, Clone, Deserialize)]
pub struct Place {
    pub point: [f64; 3],
    /// whether the same kind of lesion was measured there
    pub found: bool,
}

/// Find lesions marked on `earlier` (points in it, mm) on the current scan.
pub fn place(current: &Scan, earlier: &Scan, points: &[[f64; 3]]) -> Result<Vec<Place>> {
    let request = json!({
        "model": "place",
        "study_uid": current.study_uid,
        "series_uid": current.series_uid,
        "prior_study_uid": earlier.study_uid,
        "prior_series_uid": earlier.series_uid,
        "points": points,
    });
    let mut result = run_job(request, |_| {})?;
    Ok(serde_json::from_value(result["places"].take())?)
}

/// Follow lesions (points in the current scan, mm) through every earlier scan.
/// `by_hand` says which of them are drawn by hand on the current one: argus
/// not being able to measure those doesn't stop the others.
pub fn track(current: &Scan, priors: &[Scan], points: &[[f64; 3]], by_hand: &[usize], stage: impl FnMut(&str)) -> Result<Track> {
    let priors: Vec<Value> = priors
        .iter()
        .map(|p| json!({"study_uid": p.study_uid, "series_uid": p.series_uid, "date": p.study_date}))
        .collect();
    let request = json!({
        "model": "track",
        "study_uid": current.study_uid,
        "series_uid": current.series_uid,
        "study_date": current.study_date,
        "points": points,
        "by_hand": by_hand,
        "priors": priors,
    });
    Ok(serde_json::from_value(run_job(request, stage)?)?)
}

/// The plan's dose for a scan. None when its study has none, which is normal.
/// with it, the program that wrote the file, empty when it doesn't say.
pub fn dose(study_uid: &str, series_uid: &str) -> Result<Option<(Dose, String)>> {
    let response = get("/dose").query("study_uid", study_uid).query("series_uid", series_uid).call();
    let response = match response {
        Ok(response) => response,
        Err(ureq::Error::Status(404, _)) => return Ok(None),
        // there is one, and the service says why it can't be used
        Err(ureq::Error::Status(_, response)) => {
            let body: Value = serde_json::from_str(&response.into_string()?).unwrap_or_default();
            bail!("{}", body["detail"].as_str().unwrap_or("the dose could not be read"))
        }
        Err(e) => return Err(e.into()),
    };

    let header = response.header("X-Geometry").context("no geometry")?;
    let geometry: Geometry = serde_json::from_str(header)?;
    let from: String = response.header("X-Dose-From").and_then(|name| serde_json::from_str(name).ok()).unwrap_or_default();

    let mut bytes = Vec::new();
    response.into_reader().read_to_end(&mut bytes)?;
    Ok(Some((Dose::from_bytes(geometry, &bytes)?, from)))
}