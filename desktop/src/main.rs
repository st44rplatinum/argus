#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod dose;
mod folder;
mod hand;
mod import;
mod launch;
mod protocol;
mod service;
mod space;
mod store;
mod timeline;
mod visit;
mod volume;

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::mpsc::{self, Sender};
use std::thread;

use slint::winit_030::WinitWindowAccessor;
use slint::winit_030::winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
use slint::{Color, Image, Model, ModelRc, Rgba8Pixel, SharedPixelBuffer, VecModel, Weak};

use dose::Dose;
use hand::Drawn;
use service::{Margins, Measured, Place, Scan};
use store::{Lesion, Ruler};
use timeline::{Measurement, Outline, Spread, Track, change, summary, within};
use volume::{Volume, Window};

slint::include_modules!();

// one colour per lesion
const COLOURS: [[u8; 3]; 6] = [
    [0x60, 0xa5, 0xfa],
    [0xf5, 0x9e, 0x0b],
    [0x34, 0xd3, 0x99],
    [0xf4, 0x72, 0xb6],
    [0xa7, 0x8b, 0xfa],
    [0xf8, 0x71, 0x71],
];

/// By lesion number, so a lesion keeps its colour when another is deleted.
fn colour(id: usize) -> [u8; 3] {
    COLOURS[(id + COLOURS.len() - 1) % COLOURS.len()]
}

// soft tissue, liver, lung, bone: keys 1 to 4
const PRESETS: [Window; 4] = [
    Window::SOFT_TISSUE,
    Window { center: 30.0, width: 150.0 },
    Window { center: -600.0, width: 1500.0 },
    Window { center: 400.0, width: 1800.0 },
];

// CTV and PTV, drawn as plain margins around the GTV
const RINGS: [&str; 2] = ["CTV", "PTV"];
const MARGIN_COLOURS: [[u8; 3]; 2] = [[0xfd, 0xe0, 0x47], [0x67, 0xe8, 0xf9]];

fn ui_colour(c: [u8; 3]) -> Color {
    Color::from_rgb_u8(c[0], c[1], c[2])
}

/// A tracked measurement opened on its own scan, unaligned, as it was measured.
struct Check {
    lesion: usize,
    row: usize,
    series_uid: String,
    slice: Option<usize>,
}

/// a plan's dose, and what its lines are drawn from. all of it goes with the
/// scan, so a dose typed for one patient is never used for the next.
struct ShownDose {
    dose: Dose,
    /// the program that made the plan
    from: String,
    highest: f32,
    /// what 100 % is, once typed. until then it's the highest dose
    prescribed: Option<f32>,
    /// the dose at every pixel of the slice last drawn, and which slice
    plane: RefCell<Option<(usize, Vec<Option<f32>>)>>,
}

impl ShownDose {
    fn new(dose: Dose, from: String) -> Self {
        Self { highest: dose.highest(), dose, from, prescribed: None, plane: RefCell::new(None) }
    }

    fn gy(&self, percent: f32) -> f32 {
        self.prescribed.unwrap_or(self.highest) * percent / 100.0
    }
}

/// What is on screen now.
struct View {
    scans: Vec<Scan>,
    /// the open patient's scans, one for each visit, newest first: [0] is the
    /// current one
    patient: Vec<Scan>,
    /// all the series of each of those visits
    series: Vec<Vec<Scan>>,
    compare: Option<usize>,
    current: Option<Volume>,
    /// the plan's dose for the current scan, if it has one
    dose: Option<ShownDose>,
    /// bumped whenever the current scan changes, so an old dose is dropped
    dose_request_id: u64,
    /// whether the isodose lines are drawn
    isodose: bool,
    /// the prior, aligned onto the current scan's grid
    prior: Option<Volume>,
    slice: usize,
    window: Window,
    marking: bool,
    lesions: Vec<Lesion>,
    rulers: Vec<Ruler>,
    measuring: bool,
    /// outlines drawn by hand, on any of the patient's scans
    drawn: Vec<Drawn>,
    /// the lesion to draw around next
    outlining: Option<usize>,
    /// the line being drawn, while the button is down
    trace: Option<Trace>,
    track: Option<Track>,
    /// what a running track job is doing
    tracking: Option<String>,
    /// bumped whenever the lesions change, so an old result is dropped
    generation: u64,
    unplaced: Option<Unplaced>,
    /// numbers of the lesions not found on this scan, which have no size here
    lost: Vec<usize>,
    /// how the lesions were saved before Argus moved them onto this scan, until
    /// the doctor changes them here
    before: Option<Box<store::Saved>>,
    check: Option<Check>,
    /// earlier scans as stored, for Check
    natives: HashMap<String, Volume>,
    /// each lesion measured on the current scan when marked, by lesion number
    measured: HashMap<usize, Result<Measured, String>>,
    /// the lesion just marked, whose size goes in the status bar
    announce: Option<usize>,
    margins: bool,
    margins_mm: Margins,
    /// the same numbers in the boxes of the panel
    margin_cells: [Rc<VecModel<i32>>; 2],
    /// the mouse over each viewport, image pixels
    probes: [Option<(f32, f32)>; 2],
    importing: bool,
}

/// Lesions marked while an earlier scan was the current one, until they are
/// found on this one.
struct Unplaced {
    lesions: Vec<Lesion>,
    /// the scan their points are on, None once Argus can't use it
    scan: Option<Scan>,
}

/// a line being drawn around a lesion, on one slice of one scan
struct Trace {
    /// in the second viewport, on an earlier scan
    prior: bool,
    series_uid: String,
    slice: usize,
    points: Vec<[f64; 2]>,
}

/// What a loading thread sends back. Each carries what it was for, so an
/// answer that arrives after the doctor moved on is dropped.
enum Loaded {
    Starting(String),
    Scans(anyhow::Result<Vec<Scan>>),
    Current(String, anyhow::Result<Volume>),
    PriorStage(String, String),
    Prior(String, anyhow::Result<Volume>),
    TrackStage(u64, String),
    Track(u64, anyhow::Result<Track>),
    Placed(u64, anyhow::Result<Vec<Place>>),
    Native(String, anyhow::Result<Volume>),
    /// scan, lesion number, its point, and what was measured there
    Measured(String, usize, [f64; 3], anyhow::Result<Measured>),
    /// the same for an outline drawn by hand
    Outlined(String, usize, [f64; 3], anyhow::Result<Drawn>),
    ImportStage(String),
    /// None when no folder was picked
    Imported(anyhow::Result<Option<import::Imported>>),
    /// None when the study has no dose, else the dose and the program it's from
    DoseLoaded(u64, anyhow::Result<Option<(Dose, String)>>),
}

pub fn pretty_date(d: &str) -> String {
    if d.len() == 8 && d.is_ascii() { format!("{}-{}-{}", &d[..4], &d[4..6], &d[6..]) } else { d.to_string() }
}

fn image(rgba: &[u8], volume: &Volume) -> Image {
    let [_, rows, columns] = volume.geometry.shape;
    Image::from_rgba8(SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(rgba, columns as u32, rows as u32))
}

fn model<T: Clone + 'static>(items: Vec<T>) -> ModelRc<T> {
    ModelRc::new(VecModel::from(items))
}

fn plural(n: usize, word: &str) -> String {
    format!("{n} {word}{}", if n == 1 { "" } else { "s" })
}

#[cfg(windows)]
fn copy(text: &str) -> anyhow::Result<()> {
    clipboard_win::set_clipboard_string(&text.replace('\n', "\r\n")).map_err(|e| anyhow::anyhow!("{e}"))
}

#[cfg(not(windows))]
fn copy(text: &str) -> anyhow::Result<()> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    // without a UTF-8 locale pbcopy garbles the ± and ×
    let mut pbcopy = Command::new("pbcopy").env("LC_CTYPE", "UTF-8").stdin(Stdio::piped()).spawn()?;
    // the pipe closes at the end of this line, which is when pbcopy stops reading
    pbcopy.stdin.take().expect("piped").write_all(text.as_bytes())?;
    anyhow::ensure!(pbcopy.wait()?.success(), "pbcopy failed");
    Ok(())
}

/// Colour one pixel of the slice shown, given as a stored (row, column).
fn put(rgba: &mut [u8], volume: &Volume, row: f64, column: f64, c: [u8; 3]) {
    let [_, rows, columns] = volume.geometry.shape;
    let (row, column) = volume.geometry.flip(row, column);
    let (row, column) = (row.round(), column.round());
    if row >= 0.0 && column >= 0.0 && (row as usize) < rows && (column as usize) < columns {
        let i = (row as usize * columns + column as usize) * 4;
        rgba[i..i + 3].copy_from_slice(&c);
    }
}

fn paint_edge(rgba: &mut [u8], volume: &Volume, edge: &[[usize; 2]], c: [u8; 3]) {
    for [row, column] in edge {
        put(rgba, volume, *row as f64, *column as f64, c);
    }
}

/// Draw what grew, and its long axis, straight onto the slice's pixels.
fn paint(rgba: &mut [u8], volume: &Volume, outline: &Outline, slice: usize, c: [u8; 3]) {
    if outline.slice != slice {
        return;
    }
    paint_edge(rgba, volume, &outline.edge, c);
    if let [a, b] = outline.long_axis[..] {
        let (a, b) = ([a[0] as f64, a[1] as f64], [b[0] as f64, b[1] as f64]);
        let steps = (b[0] - a[0]).abs().max((b[1] - a[1]).abs()).max(1.0);
        for s in 0..=steps as usize {
            let t = s as f64 / steps;
            put(rgba, volume, a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, [255, 255, 255]);
        }
    }
}

/// The Hounsfield value under the mouse in a viewport, if it is on the image.
fn probe_text(view: &View, which: usize) -> String {
    let Some((x, y)) = view.probes[which] else { return String::new() };
    let (volume, slice) = match (which, &view.check) {
        (0, _) => (view.current.as_ref(), Some(view.slice)),
        (_, Some(check)) => (view.natives.get(&check.series_uid), check.slice),
        (_, None) => (view.prior.as_ref(), Some(view.slice)),
    };
    let (Some(volume), Some(slice)) = (volume, slice) else { return String::new() };
    let Some(hu) = hu_at(volume, slice, x, y) else { return String::new() };
    let mut text = format!("{hu} HU");

    // only on the current scan: the plan wasn't made on the earlier one
    if which == 0 {
        if let Some(gy) = view.dose.as_ref().and_then(|shown| dose_at(&shown.dose, volume, slice, x, y)) {
            text.push_str(&format!(" · {gy:.1} Gy"));
        }
    }
    text
}

/// The dose at the same pixel as the HU: flipped back, then into the patient.
fn dose_at(dose: &Dose, volume: &Volume, slice: usize, x: f32, y: f32) -> Option<f32> {
    let (row, column) = volume.geometry.flip(y.floor() as f64, x.floor() as f64);
    dose.at(volume.geometry.to_patient([slice as f64, row, column]))
}

/// draw the isodose lines of one slice of the current scan
fn paint_dose(rgba: &mut [u8], volume: &Volume, shown: &ShownDose, slice: usize) {
    let mut kept = shown.plane.borrow_mut();
    // worked out once per slice, not again for every change of window
    if kept.as_ref().is_none_or(|(of, _)| *of != slice) {
        *kept = Some((slice, shown.dose.on_slice(&volume.geometry, slice)));
    }
    let Some((_, plane)) = kept.as_ref() else { return };
    // lowest first, so the higher dose stays on top where two lines meet
    for (percent, c) in dose::LEVELS.iter().rev() {
        paint_edge(rgba, volume, &dose::line(plane, volume.geometry.shape[2], shown.gy(*percent)), *c);
    }
}

/// what 100 % is now, under its box
fn dose_note(shown: &ShownDose) -> String {
    match shown.prescribed {
        Some(_) => format!("The highest dose in the file is {:.1} Gy.", shown.highest),
        None => format!("100 % is now the highest dose in the file, {:.1} Gy. Type the prescribed dose to change it.", shown.highest),
    }
}

/// the dose part of the panel, except the box, which may be being typed in
fn dose_panel(ui: &AppWindow, view: &View) {
    ui.set_has_dose(view.dose.is_some());
    let Some(shown) = &view.dose else { return };
    let from = if shown.from.is_empty() { "a program the file doesn't name" } else { shown.from.as_str() };
    let lines = dose::LEVELS
        .iter()
        .map(|(percent, c)| LegendItem { text: format!("{percent:.0} % · {:.1} Gy", shown.gy(*percent)).into(), colour: ui_colour(*c) })
        .collect();
    ui.set_isodose(view.isodose);
    ui.set_dose_from(format!("Dose from {from}. Argus only shows it.").into());
    ui.set_dose_note(dose_note(shown).into());
    ui.set_dose_lines(model(lines));
}

/// The value drawn at image pixel (x, y) of a slice as shown.
fn hu_at(volume: &Volume, slice: usize, x: f32, y: f32) -> Option<i16> {
    if x < 0.0 || y < 0.0 {
        return None;
    }
    let (row, column) = volume.geometry.flip(y.floor() as f64, x.floor() as f64);
    if row < 0.0 || column < 0.0 {
        return None;
    }
    volume.hu(slice, row as usize, column as usize)
}

/// Which colour is which margin, while they are shown.
fn legend(view: &View) -> ModelRc<LegendItem> {
    let ringed = |id: usize, m: &Measured| view.by_hand(id).is_none() && !m.contours.is_empty();
    let shown = view.margins && view.measured.iter().any(|(id, m)| m.as_ref().is_ok_and(|m| ringed(*id, m)));
    let items = if shown {
        // a ring with no margin is the one inside it, and isn't drawn
        (0..2)
            .filter(|i| view.margins_mm[*i].iter().any(|mm| *mm > 0.0))
            .map(|i| LegendItem { text: ring_text(i, &view.margins_mm[i]).into(), colour: ui_colour(MARGIN_COLOURS[i]) })
            .collect()
    } else {
        vec![]
    };
    model(items)
}

/// "CTV +10 mm", or "PTV +6–10 mm" when the directions differ.
fn ring_text(ring: usize, mm: &[f64; 6]) -> String {
    let low = mm.iter().copied().fold(f64::MAX, f64::min);
    let high = mm.iter().copied().fold(0.0, f64::max);
    let range = if low == high { format!("{high:.0}") } else { format!("{low:.0}–{high:.0}") };
    format!("{} +{range} mm", RINGS[ring])
}

/// van Herk's margin from CTV to PTV, so that 90% of patients get at least 95%
/// of the dose on the CTV. Takes the SDs of the set-up errors, all in mm.
fn van_herk(systematic: f64, random: f64) -> f64 {
    2.5 * systematic + 0.7 * random
}

/// The margin for what was typed, "–" until both are numbers.
fn van_herk_text(systematic: &str, random: &str) -> String {
    let mm = |text: &str| text.trim().replace(',', ".").parse::<f64>().ok().filter(|sd| (0.0..=30.0).contains(sd));
    match (mm(systematic), mm(random)) {
        (Some(systematic), Some(random)) => format!("{:.1}", van_herk(systematic, random)),
        _ => "–".into(),
    }
}

fn margins_label(m: &Margins) -> String {
    format!("Show margins: {}, {}", ring_text(0, &m[0]), ring_text(1, &m[1]))
}

/// Set the margins, in the panel too, and measure every lesion with them.
fn change_margins(ui: &AppWindow, view: &mut View, margins: Margins, send: &Sender<Loaded>) {
    view.margins_mm = margins;
    ui.set_margins_label(margins_label(&margins).into());
    for (cells, six) in view.margin_cells.iter().zip(&margins) {
        for (i, mm) in six.iter().enumerate() {
            // one by one: a new list would rebuild the boxes, and the one being
            // typed in would lose the keys
            if cells.row_data(i) != Some(*mm as i32) {
                cells.set_row_data(i, *mm as i32);
            }
        }
    }
    // the rings come back at the new size about a second later
    measure(view, view.lesions.clone(), send, &ui.as_weak());
    show(ui, view);
    panel(ui, view);
}

/// Measure lesions on the current scan, one after another, off the window's thread.
fn measure(view: &View, lesions: Vec<Lesion>, send: &Sender<Loaded>, ui: &Weak<AppWindow>) {
    let Some(scan) = view.patient.first().cloned() else { return };
    let margins = view.margins_mm;
    // where a lesion wasn't found, a size would be of something else
    let lesions: Vec<Lesion> = lesions.into_iter().filter(|l| !view.lost.contains(&l.id)).collect();
    spawn(send, ui, move |deliver| {
        for lesion in lesions {
            let result = service::measure(&scan, lesion.point, margins);
            deliver(Loaded::Measured(scan.series_uid.clone(), lesion.id, lesion.point, result));
        }
    });
}

/// Numbered rings for lesions near this slice. A lesion whose outline is
/// drawn here loses its ring, which would cover a small one, and its number
/// moves to the outline's top right corner.
fn markers(volume: &Volume, points: &[(usize, [f64; 3])], slice: usize, outlines: &[(usize, &Outline)]) -> ModelRc<Marker> {
    let items = points
        .iter()
        .filter_map(|(i, point)| {
            let [z, row, column] = volume.geometry.to_voxel(*point);
            let away = (z - slice as f64).abs();
            let drawn = outlines.iter().find(|(o, outline)| o == i && outline.slice == slice && !outline.edge.is_empty());
            // an outline drawn far from where the lesion was marked still gets its number
            if away > 6.0 && drawn.is_none() {
                return None;
            }
            let (x, y) = match drawn {
                Some((_, outline)) => corner(volume, outline),
                None => {
                    let (row, column) = volume.geometry.flip(row, column);
                    ((column + 0.5) as f32, (row + 0.5) as f32)
                }
            };
            Some(Marker {
                x,
                y,
                label: i.to_string().into(),
                colour: ui_colour(colour(*i)),
                near: away <= 1.0 || drawn.is_some(),
                ring: drawn.is_none(),
            })
        })
        .collect();
    model(items)
}

/// Top right of an outline as shown, in image pixels.
fn corner(volume: &Volume, outline: &Outline) -> (f32, f32) {
    let shown = outline.edge.iter().map(|[row, column]| volume.geometry.flip(*row as f64, *column as f64));
    let (top, right) = shown.fold((f64::MAX, f64::MIN), |(t, r), (row, column)| (t.min(row), r.max(column)));
    (right as f32, top as f32)
}

/// The lesion already marked where a click at `point`, stored `[slice, row,
/// column]`, lands: inside its outline on that slice, or on its own spot.
fn marked_at(
    lesions: &[Lesion],
    measured: &HashMap<usize, Result<Measured, String>>,
    drawn: &[Drawn],
    scan: &str,
    point: [f64; 3],
    at: [usize; 3],
) -> Option<usize> {
    let [slice, row, column] = at;
    let found = lesions.iter().find(|l| {
        // a second click before the first is measured
        let near = (0..3).map(|k| (l.point[k] - point[k]).powi(2)).sum::<f64>().sqrt() < 3.0;
        // where argus took in too much, the lesion beside it can still be marked
        if let Some(d) = hand::find(drawn, l.id, scan) {
            return near || d.measured.outline.as_ref().is_some_and(|o| o.slice == slice && inside(&o.edge, row, column));
        }
        let Some(Ok(m)) = measured.get(&l.id) else { return near };
        let gtv = m.contours.iter().filter(|c| c.ring == "GTV").map(|c| (c.slice, &c.edge));
        let mut edges = gtv.chain(m.outline.iter().map(|o| (o.slice, &o.edge)));
        near || edges.any(|(s, edge)| s == slice && inside(edge, row, column))
    });
    found.map(|l| l.id)
}

/// The nearest lesion not found on this scan, if it is within 15 mm of a click.
fn lost_near(lesions: &[Lesion], lost: &[usize], point: [f64; 3]) -> Option<usize> {
    let away = |l: &Lesion| (0..3).map(|k| (l.point[k] - point[k]).powi(2)).sum::<f64>().sqrt();
    let near = lesions.iter().filter(|l| lost.contains(&l.id) && away(l) <= 15.0);
    near.min_by(|a, b| away(a).total_cmp(&away(b))).map(|l| l.id)
}

/// Whether (row, column) lies within an outline's edge pixels, across and down.
fn inside(edge: &[[usize; 2]], row: usize, column: usize) -> bool {
    let between = |line: Vec<usize>, at: usize| line.iter().min().is_some_and(|a| *a <= at) && line.iter().max().is_some_and(|b| at <= *b);
    between(edge.iter().filter(|e| e[0] == row).map(|e| e[1]).collect(), column)
        && between(edge.iter().filter(|e| e[1] == column).map(|e| e[0]).collect(), row)
}

fn slice_text(slice: usize, slices: usize) -> String {
    // stored feet first, counted from the head
    format!("Slice {} / {slices}", slices - slice)
}

fn show(ui: &AppWindow, view: &View) {
    let Some(current) = &view.current else { return };
    let [slices, rows, columns] = current.geometry.shape;
    let current_date = &view.patient[0].study_date;

    let mut rgba = current.render(view.slice, view.window);
    // first, so the lesion's own rings end on top
    if let (true, Some(shown)) = (view.isodose, &view.dose) {
        paint_dose(&mut rgba, current, shown, view.slice);
    }
    // outlines on this slice, which move each lesion's number off its ring
    let mut drawn: Vec<(usize, Outline)> = vec![];
    for lesion in &view.lesions {
        let quick = view.measured.get(&lesion.id).and_then(|m| m.as_ref().ok());
        // Track's, once it has run; the same measurement as on marking
        let tracked = view.track.as_ref().and_then(|t| t.lesions.iter().find(|l| l.id == lesion.id)?.at(current_date)?.outline.clone());
        let drawing = view.by_hand(lesion.id);
        let outline = drawing.and_then(|d| d.measured.outline.clone()).or(tracked).or_else(|| quick?.outline.clone());
        // margins grow the whole lesion, and a drawing is only one slice of it
        if let (true, Some(quick), None) = (view.margins, quick, drawing) {
            let here = |ring: &str| quick.contours.iter().find(|c| c.slice == view.slice && c.ring == ring);
            // widest first, so the lesion's own outline ends on top
            for i in [1, 0] {
                // rings of an old size are not drawn; the new ones are on their way
                if let (true, Some(c)) = (quick.margins_mm == view.margins_mm, here(RINGS[i])) {
                    paint_edge(&mut rgba, current, &c.edge, MARGIN_COLOURS[i]);
                }
            }
            if let Some(gtv) = here("GTV") {
                paint_edge(&mut rgba, current, &gtv.edge, colour(lesion.id));
                drawn.push((lesion.id, Outline { slice: view.slice, edge: gtv.edge.clone(), long_axis: vec![] }));
            }
        }
        if let Some(outline) = outline {
            paint(&mut rgba, current, &outline, view.slice, colour(lesion.id));
            drawn.push((lesion.id, outline));
        }
    }
    let outlines: Vec<(usize, &Outline)> = drawn.iter().map(|(i, o)| (*i, o)).collect();
    ui.set_legend(legend(view));
    ui.set_probe_text(probe_text(view, 0).into());
    ui.set_prior_probe_text(probe_text(view, 1).into());
    let points: Vec<(usize, [f64; 3])> = view.lesions.iter().map(|l| (l.id, l.point)).collect();
    ui.set_slice(image(&rgba, current));
    ui.set_image_width(columns as i32);
    ui.set_image_height(rows as i32);
    ui.set_markers(markers(current, &points, view.slice, &outlines));
    let rulers = view
        .rulers
        .iter()
        .filter(|r| r.scan == view.patient[0].series_uid && r.slice == view.slice)
        .map(|r| RulerLine { x1: r.a[0], y1: r.a[1], x2: r.b[0], y2: r.b[1], label: format!("{:.1} mm", r.mm).into() })
        .collect();
    ui.set_rulers(model(rulers));
    ui.set_preset(PRESETS.iter().position(|p| *p == view.window).map_or(-1, |i| i as i32));
    ui.set_slice_text(slice_text(view.slice, slices).into());
    ui.set_window_text(format!("W {:.0}  L {:.0}", view.window.width, view.window.center).into());

    match &view.check {
        Some(check) => {
            let (Some(native), Some(slice)) = (view.natives.get(&check.series_uid), check.slice) else { return };
            let Some(lesion) = view.track.as_ref().map(|t| &t.lesions[check.lesion]) else { return };
            let (id, m) = (lesion.id, &lesion.measurements[check.row]);
            let mut rgba = native.render(slice, view.window);
            if let Some(outline) = &m.outline {
                paint(&mut rgba, native, outline, slice, colour(id));
            }
            let [slices, rows, columns] = native.geometry.shape;
            let point: Vec<(usize, [f64; 3])> = m.point.map(|p| (id, p)).into_iter().collect();
            ui.set_prior_slice(image(&rgba, native));
            ui.set_prior_width(columns as i32);
            ui.set_prior_height(rows as i32);
            let outline: Vec<(usize, &Outline)> = m.outline.iter().map(|o| (id, o)).collect();
            ui.set_prior_markers(markers(native, &point, slice, &outline));
            ui.set_prior_slice_text(slice_text(slice, slices).into());
        }
        None => {
            // the aligned copy is built on the current scan's grid, so the
            // same slice number and the same points apply
            if let Some(prior) = view.prior.as_ref().filter(|p| p.geometry.shape == current.geometry.shape) {
                ui.set_prior_slice(image(&prior.render(view.slice, view.window), prior));
                ui.set_prior_width(columns as i32);
                ui.set_prior_height(rows as i32);
                ui.set_prior_markers(markers(current, &points, view.slice, &[]));
                ui.set_prior_slice_text(slice_text(view.slice, slices).into());
            }
        }
    }
}

/// Days since 1970 for a YYYYMMDD date (Howard Hinnant's days_from_civil).
fn days(date: &str) -> f64 {
    let n = |a: usize, b: usize| date.get(a..b).and_then(|s| s.parse::<i64>().ok()).unwrap_or(1);
    let (y, m, d) = (n(0, 4), n(4, 6), n(6, 8));
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    (era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719468) as f64
}

/// "25.0 ± 0.4", or "25.0" without a spread. "25.0?" when its edge isn't clear.
fn long_axis_text(mm: f64, spread: Option<&Spread>) -> String {
    match spread {
        Some(s) if s.unclear => format!("{mm:.1}?"),
        Some(s) => format!("{mm:.1} ± {:.1}", s.plus_minus(mm)),
        None => format!("{mm:.1}"),
    }
}

/// The change in long axis, "≈" when it is inside both spreads. Empty when
/// either size has a "?": it can be wrong, and then so is the change.
fn change_text(from: &Measurement, to: &Measurement) -> String {
    if from.unclear() || to.unclear() {
        return String::new();
    }
    let text = change(from.long_axis_mm, to.long_axis_mm);
    if within(from, to) { format!("≈{text}") } else { text }
}

/// Show the cards, in place when there are as many as before: new ones would
/// take the keyboard from a name being typed.
fn show_cards(ui: &AppWindow, cards: Vec<LesionCard>) {
    let shown = ui.get_cards();
    if shown.row_count() != cards.len() {
        ui.set_cards(model(cards));
        return;
    }
    for (i, card) in cards.into_iter().enumerate() {
        shown.set_row_data(i, card);
    }
}

/// The right-hand panel and the Track button.
fn panel(ui: &AppWindow, view: &View) {
    let notes = protocol::notes(&view.patient);
    ui.set_scan_notes(model(notes.into_iter().map(|n| ScanNote { text: n.text.into(), warn: n.warn }).collect()));
    let marked = view.lesions.len();
    let priors = view.patient.len().saturating_sub(1);
    ui.set_lesion_count(marked as i32);
    ui.set_can_track(marked > 0 && priors > 0 && view.tracking.is_none() && view.current.is_some());
    ui.set_can_copy(view.track.is_some() && view.tracking.is_none());
    ui.set_can_edit(view.tracking.is_none());
    dose_panel(ui, view);
    ui.set_track_label(
        match &view.tracking {
            Some(stage) => format!("Tracking… {stage}"),
            None if priors == 0 => "No earlier scans".into(),
            None if marked == 0 => "Track".into(),
            None => format!("Track {} through {}", plural(marked, "lesion"), plural(priors, "earlier scan")),
        }
        .into(),
    );

    let Some(track) = &view.track else {
        ui.set_hint(
            if let Some((lesions, scan)) = view.placing() {
                format!("Finding the {} {} on this scan. This takes 1-2 minutes.", plural(lesions.len(), "lesion"), came_from(scan, &view.patient[0]))
            } else if marked == 0 {
                "Turn on Mark lesion, then click each lesion on the current scan.".to_string()
            } else {
                format!("{} marked. Track measures each one in every earlier scan.", plural(marked, "lesion"))
            }
            .into(),
        );
        let cards = view
            .lesions
            .iter()
            .map(|l| LesionCard {
                title: format!("Lesion {}", l.id).into(),
                name: l.name.as_str().into(),
                colour: ui_colour(colour(l.id)),
                latest: match (view.by_hand(l.id), view.measured.get(&l.id)) {
                    (Some(d), _) => format!("{:.1} × {:.1} mm", d.measured.long_axis_mm, d.measured.short_axis_mm),
                    (_, Some(Ok(m))) => format!("{} × {:.1} mm", long_axis_text(m.long_axis_mm, m.spread.as_ref()), m.short_axis_mm),
                    _ if view.lost.contains(&l.id) => "not found".into(),
                    (_, Some(Err(_))) => "not measured".into(),
                    (_, None) => "measuring…".into(),
                }
                .into(),
                // nothing to compare with yet, so its average HU goes there
                change: match (view.by_hand(l.id), view.measured.get(&l.id)) {
                    (Some(d), _) => d.measured.mean_hu,
                    (_, Some(Ok(m))) => m.mean_hu,
                    _ => None,
                }
                .map(timeline::hu_text)
                .unwrap_or_default()
                .into(),
                within: false,
                drawing: view.outlining == Some(l.id),
                hand_note: view.hand_note(l.id).into(),
                can_undo: view.by_hand(l.id).is_some(),
                rows: model(vec![]),
            })
            .collect();
        show_cards(ui, cards);
        ui.set_lines(model(vec![]));
        ui.set_dots(model(vec![]));
        ui.set_labels(model(vec![]));
        ui.set_sums(model(vec![]));
        ui.set_sum_title("".into());
        ui.set_later(model(vec![]));
        return;
    };
    ui.set_hint("".into());

    // chart: long axis over time, spaced by real dates
    let (w, h, left, right, top_pad, bottom) = (316.0, 120.0, 30.0, 8.0, 8.0, 18.0);
    let times: Vec<f64> = track.dates.iter().map(|d| days(d)).collect();
    let t0 = times.iter().cloned().fold(f64::MAX, f64::min);
    let t1 = times.iter().cloned().fold(f64::MIN, f64::max);
    let x = |d: &str| if t1 <= t0 { (left + w - right) / 2.0 } else { left + (days(d) - t0) / (t1 - t0) * (w - left - right) };
    let biggest = track.lesions.iter().flat_map(|l| l.measurements.iter().filter(|m| m.seen).map(|m| m.long_axis_mm));
    let top = (biggest.fold(10.0, f64::max) * 1.15 / 10.0).ceil() * 10.0;
    let y = |mm: f64| top_pad + (1.0 - mm / top) * (h - top_pad - bottom);

    let mut lines = vec![];
    let mut dots = vec![];
    for lesion in &track.lesions {
        let i = lesion.id;
        let seen: Vec<&Measurement> = lesion.measurements.iter().filter(|m| m.seen).collect();
        // a line through a size with a "?" would show a change too
        let clear: Vec<&&Measurement> = seen.iter().filter(|m| !m.unclear()).collect();
        let commands: Vec<String> = clear
            .iter()
            .enumerate()
            .map(|(k, m)| format!("{} {:.1} {:.1}", if k == 0 { "M" } else { "L" }, x(&m.date), y(m.long_axis_mm)))
            .collect();
        if clear.len() > 1 {
            lines.push(ChartLine { colour: ui_colour(colour(i)), commands: commands.join(" ").into() });
        }
        for m in seen {
            let shade = if m.unclear() { 0.4 } else { 1.0 };
            dots.push(ChartDot { x: x(&m.date) as f32, y: y(m.long_axis_mm) as f32, colour: ui_colour(colour(i)).with_alpha(shade) });
        }
    }
    // the chart shows when there is a line; a lone dot still needs one
    if lines.is_empty() {
        lines.push(ChartLine { colour: Color::from_argb_u8(0, 0, 0, 0), commands: "M 0 0".into() });
    }
    let mut labels: Vec<ChartLabel> = [0.0, top / 2.0, top]
        .iter()
        .map(|mm| ChartLabel { x: 15.0, y: y(*mm) as f32, text: format!("{mm:.0}").into() })
        .collect();
    for d in &track.dates {
        labels.push(ChartLabel {
            x: x(d).clamp(left + 12.0, w - 14.0) as f32,
            y: 112.0,
            text: format!("{}/{}", d.get(4..6).unwrap_or(""), d.get(2..4).unwrap_or("")).into(),
        });
    }
    ui.set_lines(model(lines));
    ui.set_dots(model(dots));
    ui.set_labels(model(labels));

    let cards = track
        .lesions
        .iter()
        .map(|lesion| {
            let first = lesion.first_seen();
            let last = lesion.measurements.iter().rev().find(|m| m.seen);
            let rows = lesion
                .measurements
                .iter()
                .map(|m| match first {
                    Some(f) if m.seen => LesionRow {
                        date: pretty_date(&m.date).into(),
                        size: format!("{:.1}{} × {:.1} mm", m.long_axis_mm, if m.unclear() { "?" } else { "" }, m.short_axis_mm).into(),
                        // one slice has no volume
                        volume: if m.by_hand { "by hand".into() } else { format!("{:.2} ml", m.volume_mm3 / 1000.0).into() },
                        change: if m.date == f.date { "".into() } else { change_text(f, m).into() },
                        within: m.date != f.date && within(f, m),
                        seen: true,
                        by_hand: m.by_hand,
                        hu: m.mean_hu.map(timeline::hu_text).unwrap_or_default().into(),
                    },
                    _ => LesionRow {
                        date: pretty_date(&m.date).into(),
                        size: if m.unmeasured { "not measured" } else { "not seen" }.into(),
                        volume: "".into(),
                        change: "".into(),
                        within: false,
                        seen: false,
                        by_hand: false,
                        hu: "".into(),
                    },
                })
                .collect();
            LesionCard {
                title: format!("Lesion {}", lesion.id).into(),
                name: view.lesions.iter().find(|l| l.id == lesion.id).map_or("", |l| l.name.as_str()).into(),
                colour: ui_colour(colour(lesion.id)),
                latest: last
                    .map(|m| format!("{} mm", long_axis_text(m.long_axis_mm, m.spread.as_ref())))
                    .unwrap_or(if lesion.unmeasured() { "not measured" } else { "not seen" }.into())
                    .into(),
                change: match (first, last) {
                    (Some(f), Some(l)) if f.date != l.date => change_text(f, l).into(),
                    _ => "".into(),
                },
                within: matches!((first, last), (Some(f), Some(l)) if f.date != l.date && within(f, l)),
                drawing: view.outlining == Some(lesion.id),
                hand_note: view.hand_note(lesion.id).into(),
                // on its row instead
                can_undo: false,
                rows: model(rows),
            }
        })
        .collect();
    show_cards(ui, cards);

    let sums = timeline::sums(track);
    // no change from or to a sum with a "?" in it
    let base = sums.rows.iter().find(|r| Some(&r.date) == sums.baseline.as_ref() && !r.unclear).and_then(|r| r.mm);
    let rows = sums
        .rows
        .iter()
        // with nothing measured at all there is no sum
        .filter(|_| sums.targets > 0)
        .map(|r| SumRow {
            date: pretty_date(&r.date).into(),
            text: match r.mm {
                Some(mm) => format!("{mm:.1}{} mm", if r.unclear { "?" } else { "" }),
                None => format!("– ({} of {} measured)", r.seen, sums.targets),
            }
            .into(),
            change: match (base, r.mm) {
                (Some(b), Some(mm)) if Some(&r.date) != sums.baseline.as_ref() && !r.unclear => change(b, mm).into(),
                _ => "".into(),
            },
        })
        .collect();
    ui.set_sums(model(rows));
    ui.set_sum_title(format!("Sum of long axes, {} at baseline", plural(sums.targets, "lesion")).into());
    let later = sums
        .later
        .iter()
        .map(|(id, date)| format!("{} is not in the sum: first seen {}.", store::label(&view.lesions, *id), pretty_date(date)));
    let unmeasured = sums
        .unmeasured
        .iter()
        .map(|id| format!("{} is not in the sum: no size at baseline. Click that row and draw around it.", store::label(&view.lesions, *id)));
    ui.set_later(model(later.chain(unmeasured).map(|text| text.into()).collect()));
}

fn register_stage(stage: &str) -> &'static str {
    match stage {
        "queued" => "Waiting for another job to finish…",
        "rigid" => "Lining up the scans…",
        "deformable" => "Fine-tuning the alignment…",
        "storing" => "Saving the aligned copy…",
        _ => "Loading both scans…",
    }
}

fn track_stage(stage: &str) -> String {
    match stage {
        "queued" => "waiting for another job".into(),
        "fetching" | "running" | "starting" => "loading scans".into(),
        other => other.into(),
    }
}

/// Run `work` on another thread and wake the window for each answer.
fn spawn(send: &Sender<Loaded>, ui: &Weak<AppWindow>, work: impl FnOnce(&dyn Fn(Loaded)) + Send + 'static) {
    let (send, ui) = (send.clone(), ui.clone());
    thread::spawn(move || {
        let deliver = |loaded: Loaded| {
            let _ = send.send(loaded);
            let _ = ui.upgrade_in_event_loop(|ui| ui.invoke_loaded());
        };
        work(&deliver);
    });
}

/// the series of a visit to pick from, none when there is only one.
fn series_items(visit: &[Scan], used: &Scan) -> Vec<SeriesItem> {
    if visit.len() < 2 {
        return vec![];
    }
    visit
        .iter()
        .map(|s| SeriesItem {
            title: protocol::detail(s).into(),
            detail: if s.kernel.is_empty() { format!("{} slices", s.slices) } else { format!("{} slices · {}", s.slices, s.kernel) }.into(),
            used: s.series_uid == used.series_uid,
        })
        .collect()
}

/// The open patient's scans, with which one is current and which compared.
fn show_scans(ui: &AppWindow, view: &View) {
    let items = view
        .patient
        .iter()
        .enumerate()
        .map(|(i, s)| RailItem {
            title: pretty_date(&s.study_date).into(),
            detail: format!("CT · {} slices", s.slices).into(),
            note: protocol::detail(s).into(),
            warn: protocol::differs(s, &view.patient[0]),
            series: model(series_items(&view.series[i], s)),
            tag: if i == 0 {
                "Current".into()
            } else if view.compare == Some(i) {
                "Compare".into()
            } else {
                "".into()
            },
        })
        .collect();
    ui.set_scans(model(items));
}

/// The second viewport back to the aligned prior.
fn leave_check(ui: &AppWindow, view: &mut View) {
    view.check = None;
    ui.set_prior_title("Prior".into());
    ui.set_prior_markers(model(vec![]));
    if let Some(i) = view.compare {
        ui.set_prior_date(pretty_date(&view.patient[i].study_date).into());
    } else {
        ui.set_comparing(false);
    }
    if view.prior.is_some() {
        ui.set_prior_note("Aligned to current".into());
        ui.set_prior_message("".into());
    } else {
        ui.set_prior_note("".into());
        ui.set_prior_slice(Image::default());
        ui.set_prior_slice_text("".into());
    }
}

fn start_compare(ui: &AppWindow, view: &mut View, i: usize, send: &Sender<Loaded>) {
    let (current, prior) = (view.patient[0].clone(), view.patient[i].clone());
    view.compare = Some(i);
    view.prior = None;
    leave_check(ui, view);
    ui.set_compare(i as i32);
    ui.set_comparing(true);
    show_scans(ui, view);
    ui.set_prior_message(register_stage("starting").into());

    spawn(send, &ui.as_weak(), move |deliver| {
        let uid = prior.series_uid.clone();
        let result = service::register(&current, &prior, |stage| deliver(Loaded::PriorStage(uid.clone(), stage.into())))
            .and_then(|aligned| service::volume(&current.study_uid, &aligned));
        deliver(Loaded::Prior(uid, result));
    });
}

fn close_compare(ui: &AppWindow, view: &mut View) {
    view.compare = None;
    view.prior = None;
    view.check = None;
    ui.set_compare(-1);
    ui.set_comparing(false);
}

/// put the pen down: after a drawing, or when something else is picked
fn stop_drawing(ui: &AppWindow, view: &mut View) {
    view.outlining = None;
    view.trace = None;
    ui.set_outlining(false);
    ui.set_outline_line("".into());
    ui.set_prior_outline_line("".into());
}

/// carry the line being drawn on to where the mouse is, in image pixels
fn draw_to(ui: &AppWindow, view: &mut View, x: f32, y: f32) {
    let Some(mut trace) = view.trace.take() else { return };
    if let Some(volume) = view.volume_of(&trace.series_uid) {
        hand::add(&mut trace.points, hand::stored(&volume.geometry, x, y));
        let line = hand::line(&volume.geometry, &trace.points);
        if trace.prior { ui.set_prior_outline_line(line.into()) } else { ui.set_outline_line(line.into()) }
    }
    view.trace = Some(trace);
}

/// a drawing was added or taken away
fn drawings_changed(ui: &AppWindow, view: &mut View) {
    let View { track, drawn, patient, .. } = &mut *view;
    if let Some(track) = track {
        hand::apply(track, drawn, patient);
    }
    persist(ui, view);
    show(ui, view);
    panel(ui, view);
}

/// Forget the lesions and anything measured from them.
fn reset_lesions(ui: &AppWindow, view: &mut View) {
    view.lesions.clear();
    view.drawn.clear();
    stop_drawing(ui, view);
    view.measuring = false;
    ui.set_measuring(false);
    view.track = None;
    view.tracking = None;
    view.generation += 1;
    view.unplaced = None;
    view.lost.clear();
    view.before = None;
    view.measured.clear();
    view.announce = None;
    view.marking = false;
    ui.set_marking(false);
    if view.check.is_some() {
        leave_check(ui, view);
    }
}

/// Keep the open patient's work for next time.
fn persist(ui: &AppWindow, view: &View) {
    let Some(current) = view.patient.first() else { return };
    let saved = if view.unplaced.is_some() && view.lesions.is_empty() {
        // not placed on this scan yet, so they stay as they were
        let Some(before) = &view.before else { return };
        store::Saved { rulers: view.rulers.clone(), drawn: view.drawn.clone(), ..(**before).clone() }
    } else {
        store::Saved {
            lesions: view.lesions.clone(),
            rulers: view.rulers.clone(),
            drawn: view.drawn.clone(),
            series: view.patient.iter().map(|s| s.series_uid.clone()).collect(),
            track: view.track.clone(),
            lost: view.lost.clone(),
            before: view.before.clone(),
        }
    };
    if let Err(e) = store::save(&current.patient_id, &saved) {
        ui.set_status(format!("Could not save this patient's lesions: {e}").into());
    }
}

/// where the lesions being looked for were marked.
fn came_from(scan: &Scan, current: &Scan) -> String {
    if scan.study_date == current.study_date {
        "from the other series".into()
    } else {
        format!("from {}", pretty_date(&scan.study_date))
    }
}

/// What was marked and measured last time. Lesions marked on another scan than
/// the current one are left in `unplaced`: their points are not places on this one.
fn restore(view: &mut View, saved: Option<store::Saved>) -> Option<String> {
    let mut saved = saved?;
    let current = view.patient.first()?.clone();
    let series: Vec<String> = view.patient.iter().map(|s| s.series_uid.clone()).collect();
    // of every scan, each shown only on its own
    view.rulers = std::mem::take(&mut saved.rulers);
    view.drawn = std::mem::take(&mut saved.drawn);
    if saved.series.first() != series.first() {
        if saved.lesions.is_empty() {
            return None;
        }
        let what = plural(saved.lesions.len(), "lesion");
        let scan = view.series.iter().flatten().find(|s| saved.series.first() == Some(&s.series_uid)).cloned();
        let text = match &scan {
            Some(scan) => format!("Finding the {what} {} on this scan…", came_from(scan, &current)),
            None => format!("Can't show the {what} from last time: Argus doesn't have the scan from that visit. Mark again on this one."),
        };
        view.unplaced = Some(Unplaced { lesions: saved.lesions.clone(), scan });
        saved.before = None;
        view.before = Some(Box::new(saved));
        return Some(text);
    }
    view.lesions = saved.lesions;
    view.lost = saved.lost;
    view.before = saved.before;
    let same = saved.series == series;
    if same {
        view.track = saved.track;
    }
    let rulers = view.rulers.iter().filter(|r| r.scan == current.series_uid).count();
    let what = match (view.lesions.len(), rulers) {
        (0, 0) => return None,
        (l, 0) => plural(l, "lesion"),
        (0, r) => plural(r, "ruler"),
        (l, r) => format!("{} and {}", plural(l, "lesion"), plural(r, "ruler")),
    };
    Some(match (same, &view.track) {
        (true, Some(_)) => format!("Restored {what} and the last tracking result."),
        (true, None) => format!("Restored {what}."),
        (false, _) => format!("Restored {what}. The earlier scans have changed since, so track again."),
    })
}

/// Find the lesions from an earlier scan on the current one, off the window's thread.
fn place(view: &View, send: &Sender<Loaded>, ui: &Weak<AppWindow>) {
    let Some((lesions, scan)) = view.placing() else { return };
    let points: Vec<[f64; 3]> = lesions.iter().map(|l| l.point).collect();
    let (current, earlier, generation) = (view.patient[0].clone(), scan.clone(), view.generation);
    spawn(send, ui, move |deliver| {
        deliver(Loaded::Placed(generation, service::place(&current, &earlier, &points)));
    });
}

/// "Lesion 2 was not found on this scan. …", or with more, "Lesions 2 and 5 were …"
fn lost_text(lost: &[usize]) -> String {
    let ids: Vec<String> = lost.iter().map(|id| id.to_string()).collect();
    let (who, it) = match ids.as_slice() {
        [one] => (format!("Lesion {one} was"), "it is"),
        [rest @ .., last] => (format!("Lesions {} and {last} were", rest.join(", ")), "each one is"),
        [] => return String::new(),
    };
    format!("{who} not found on this scan. Turn on Mark lesion and click where {it}, or delete what is gone.")
}

/// `pick` is a series of the newest visit to make the current scan. without
/// it, it's the one used last time.
fn open_patient(ui: &AppWindow, view: &mut View, id: &str, pick: Option<&str>, send: &Sender<Loaded>) {
    let series = visit::visits(view.scans.iter().filter(|s| s.patient_id == id).cloned());
    let saved = store::load(id).map(|saved| saved.picked(pick, &series[0]));
    let last = saved.as_ref().map(|s| s.series.clone()).unwrap_or_default();
    let scans = visit::choose(&series, &last, pick);
    let current = scans[0].clone();

    ui.set_patient_id(id.into());
    ui.set_patient_detail(span(&series).into());
    ui.set_patient_open(true);

    view.patient = scans;
    view.series = series;
    view.current = None;
    view.compare = None;
    view.prior = None;
    view.natives.clear();
    view.rulers.clear();
    view.invalidate_dose();
    reset_lesions(ui, view);
    let restored = restore(view, saved);
    // before the comparison, so they come first in the queue
    place(view, send, &ui.as_weak());
    show_scans(ui, view);
    ui.set_view_zoom(1.0);
    ui.set_view_u(0.5);
    ui.set_view_v(0.5);
    ui.set_slice(Image::default());
    ui.set_markers(model(vec![]));
    ui.set_slice_text("".into());
    ui.set_window_text("".into());
    ui.set_date(pretty_date(&current.study_date).into());
    ui.set_message("Loading…".into());
    let zoom_key = if cfg!(target_os = "macos") { "Cmd" } else { "Ctrl" };
    let help = format!("Wheel: slices. {zoom_key}+wheel or the buttons on top: zoom. Drag: pan. Right-drag: window. Double-click: fit.");
    ui.set_status(restored.unwrap_or(help).into());

    spawn(send, &ui.as_weak(), move |deliver| {
        let result = service::volume(&current.study_uid, &current.series_uid);
        deliver(Loaded::Current(current.series_uid, result));
    });

    // compare with the first scan, the baseline, until another is picked
    let oldest = view.patient.len() - 1;
    if oldest > 0 {
        start_compare(ui, view, oldest, send);
    } else {
        close_compare(ui, view);
    }
    panel(ui, view);
}

/// "4 scans · 2024-01-01 to 2025-07-01", one for each visit
fn span(visits: &[Vec<Scan>]) -> String {
    let (newest, oldest) = (&visits[0][0].study_date, &visits[visits.len() - 1][0].study_date);
    match visits.len() {
        1 => format!("1 scan · {}", pretty_date(newest)),
        n => format!("{n} scans · {} to {}", pretty_date(oldest), pretty_date(newest)),
    }
}

fn patient_ids(view: &View) -> Vec<String> {
    let mut ids: Vec<String> = view.scans.iter().map(|s| s.patient_id.clone()).collect();
    ids.sort();
    ids.dedup();
    ids
}

fn show_patients(ui: &AppWindow, view: &View) {
    let items = patient_ids(view)
        .iter()
        .map(|id| {
            let visits = visit::visits(view.scans.iter().filter(|s| &s.patient_id == id).cloned());
            RailItem { title: id.into(), detail: span(&visits).into(), tag: "".into(), note: "".into(), warn: false, series: model(vec![]) }
        })
        .collect();
    ui.set_patients(model(items));
}

/// The slice a measurement is drawn on, in its own scan.
fn slice_of(m: &Measurement, volume: &Volume) -> Option<usize> {
    let last = volume.slices() - 1;
    if let Some(outline) = &m.outline {
        return Some(outline.slice.min(last));
    }
    let z = volume.geometry.to_voxel(m.point?)[0].round();
    Some(z.clamp(0.0, last as f64) as usize)
}

fn main() -> anyhow::Result<()> {
    slint::BackendSelector::new().backend_name("winit".into()).select()?;
    let ui = AppWindow::new()?;
    let view = Rc::new(RefCell::new(View {
        scans: vec![],
        patient: vec![],
        series: vec![],
        compare: None,
        current: None,
        prior: None,
        slice: 0,
        window: Window::SOFT_TISSUE,
        marking: false,
        lesions: vec![],
        rulers: vec![],
        measuring: false,
        drawn: vec![],
        outlining: None,
        trace: None,
        track: None,
        tracking: None,
        generation: 0,
        unplaced: None,
        lost: vec![],
        before: None,
        check: None,
        natives: HashMap::new(),
        measured: HashMap::new(),
        announce: None,
        margins: false,
        margins_mm: [[10.0; 6]; 2],
        margin_cells: [Rc::new(VecModel::from(vec![10; 6])), Rc::new(VecModel::from(vec![10; 6]))],
        probes: [None, None],
        importing: false,
        dose: None,
        dose_request_id: 0,
        isodose: false,
    }));

    // Loading happens on other threads, so the window never freezes.
    let (send, received) = mpsc::channel::<Loaded>();

    let weak = ui.as_weak();
    ui.on_drag(move || {
        weak.unwrap().window().with_winit_window(|w| {
            let _ = w.drag_window();
        });
    });
    let weak = ui.as_weak();
    ui.on_minimize(move || weak.unwrap().window().set_minimized(true));
    let weak = ui.as_weak();
    ui.on_maximize(move || {
        let ui = weak.unwrap();
        let maximized = ui.window().is_maximized();
        ui.window().set_maximized(!maximized);
    });
    ui.on_close_window(|| {
        let _ = slint::quit_event_loop();
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_scroll(move |which, n| {
        let mut view = state.borrow_mut();
        // a drawing is on one slice
        if view.trace.is_some() {
            return;
        }
        // scrolling down goes towards the feet
        let step = |slice: usize, slices: usize| slice.saturating_add_signed(-n as isize).min(slices - 1);
        if which == 1 && view.check.is_some() {
            let slices = view.check.as_ref().and_then(|c| view.natives.get(&c.series_uid)).map(Volume::slices);
            if let (Some(slices), Some(check)) = (slices, view.check.as_mut()) {
                check.slice = check.slice.map(|s| step(s, slices));
            }
        } else {
            let Some(slices) = view.current.as_ref().map(Volume::slices) else { return };
            view.slice = step(view.slice, slices);
        }
        show(&weak.unwrap(), &view);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_adjust_window(move |dx, dy| {
        let mut view = state.borrow_mut();
        view.window.width = (view.window.width + dx * 2.0).clamp(1.0, 4000.0);
        view.window.center = (view.window.center + dy).clamp(-1024.0, 3071.0);
        show(&weak.unwrap(), &view);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_toggle_marking(move || {
        let mut view = state.borrow_mut();
        let ui = weak.unwrap();
        if view.placing().is_some() {
            ui.set_status("The lesions from last time are still being found on this scan. Mark new ones after that.".into());
            return;
        }
        view.marking = !view.marking;
        view.measuring &= !view.marking;
        ui.set_marking(view.marking);
        ui.set_measuring(view.measuring);
        stop_drawing(&ui, &mut view);
        panel(&ui, &view);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    let sender = send.clone();
    ui.on_mark(move |x, y| {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        let Some(current) = &view.current else { return };
        let [slices, rows, columns] = current.geometry.shape;
        let (row, column) = (y.floor() as f64, x.floor() as f64);
        if row < 0.0 || column < 0.0 || row >= rows as f64 || column >= columns as f64 {
            return;
        }
        let (row, column) = current.geometry.flip(row, column);
        let point = current.geometry.to_patient([view.slice as f64, row, column]);
        let at = [view.slice, row as usize, column as usize];
        let marked = marked_at(&view.lesions, &view.measured, &view.drawn, &view.patient[0].series_uid, point, at);
        let lost = lost_near(&view.lesions, &view.lost, point);
        if let (Some(id), true) = (lost, marked.is_none_or(|id| view.lost.contains(&id))) {
            // it keeps its number
            view.lost.retain(|l| *l != id);
            view.before = None;
            let Some(lesion) = view.lesions.iter_mut().find(|l| l.id == id) else { return };
            lesion.point = point;
            let lesion = lesion.clone();
            view.announce = Some(id);
            measure(&view, vec![lesion], &sender, &ui.as_weak());
            ui.set_status(format!("Lesion {id} is now where you clicked. Measuring…").into());
            persist(&ui, &view);
            show(&ui, &view);
            panel(&ui, &view);
            return;
        }
        if let Some(id) = marked {
            ui.set_status(format!("That is lesion {id}, already marked. To mark it again, delete it first.").into());
            return;
        }
        // drawings of lesions that were given up, or the new one could get their number
        let View { drawn, lesions, .. } = &mut *view;
        drawn.retain(|d| lesions.iter().any(|l| l.id == d.lesion));
        let id = view.lesions.iter().map(|l| l.id).max().unwrap_or(0) + 1;
        let lesion = Lesion { id, name: String::new(), point };
        view.lesions.push(lesion.clone());
        view.measured.remove(&id);
        view.announce = Some(id);
        measure(&view, vec![lesion], &sender, &ui.as_weak());
        // a new lesion makes any result, finished or running, out of date
        view.track = None;
        view.tracking = None;
        view.generation += 1;
        // whatever could not be placed is given up
        view.unplaced = None;
        view.before = None;
        if view.check.is_some() {
            leave_check(&ui, &mut view);
        }
        ui.set_status(format!("Lesion {id} marked on slice {}. Measuring…", slices - view.slice).into());
        persist(&ui, &view);
        show(&ui, &view);
        panel(&ui, &view);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_clear_lesions(move || {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        reset_lesions(&ui, &mut view);
        ui.set_status("".into());
        persist(&ui, &view);
        show(&ui, &view);
        panel(&ui, &view);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_delete_lesion(move |c| {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        let c = c as usize;
        if view.tracking.is_some() || c >= view.lesions.len() {
            return;
        }
        let gone = view.lesions.remove(c);
        view.measured.remove(&gone.id);
        view.drawn.retain(|d| d.lesion != gone.id);
        stop_drawing(&ui, &mut view);
        view.lost.retain(|id| *id != gone.id);
        view.before = None;
        let mut emptied = false;
        if let Some(track) = view.track.as_mut() {
            track.lesions.retain(|l| l.id != gone.id);
            emptied = track.lesions.is_empty();
        }
        if emptied {
            view.track = None;
        }
        match view.check.as_ref().map(|k| k.lesion) {
            Some(k) if k == c => leave_check(&ui, &mut view),
            Some(k) if k > c => view.check.as_mut().unwrap().lesion -= 1,
            _ => {}
        }
        ui.set_status(format!("Lesion {} deleted. The others keep their numbers.", gone.id).into());
        persist(&ui, &view);
        show(&ui, &view);
        panel(&ui, &view);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_rename_lesion(move |c, name| {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        let c = c as usize;
        let Some(lesion) = view.lesions.get_mut(c) else { return };
        lesion.name = name.to_string();
        let id = lesion.id;
        // also where it was moved from, in case that series is picked again
        if let Some(lesion) = view.before.as_mut().and_then(|b| b.lesions.iter_mut().find(|l| l.id == id)) {
            lesion.name = name.to_string();
        }
        // the card holds exactly what is typed, so the box never jumps
        let cards = ui.get_cards();
        if let Some(mut card) = cards.row_data(c) {
            card.name = name;
            cards.set_row_data(c, card);
        }
        persist(&ui, &view);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_toggle_measuring(move || {
        let mut view = state.borrow_mut();
        view.measuring = !view.measuring;
        view.marking &= !view.measuring;
        let ui = weak.unwrap();
        ui.set_measuring(view.measuring);
        ui.set_marking(view.marking);
        stop_drawing(&ui, &mut view);
        panel(&ui, &view);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_draw_outline(move |c| {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        let Some(id) = view.lesions.get(c as usize).map(|l| l.id) else { return };
        let was_on = view.outlining == Some(id);
        stop_drawing(&ui, &mut view);
        if view.lost.contains(&id) {
            ui.set_status(lost_text(&[id]).into());
        } else if was_on || view.tracking.is_some() {
            ui.set_status("".into());
        } else {
            view.outlining = Some(id);
            view.marking = false;
            view.measuring = false;
            ui.set_outlining(true);
            ui.set_marking(false);
            ui.set_measuring(false);
            ui.set_status(
                format!("Hold the left button and draw around lesion {id}, on the slice where it is widest. For an earlier scan, click its row first.")
                    .into(),
            );
        }
        panel(&ui, &view);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_outline_started(move |which, x, y| {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        let Some(id) = view.outlining else { return };
        let prior = which != 0;
        let at = if prior {
            // the aligned copy isn't the scan itself, so only one opened from its row
            let check = view.check.as_ref().filter(|k| view.lesions.get(k.lesion).is_some_and(|l| l.id == id));
            check.and_then(|k| Some((k.series_uid.clone(), k.slice?)))
        } else {
            view.patient.first().map(|s| (s.series_uid.clone(), view.slice))
        };
        let Some((series_uid, slice)) = at else {
            ui.set_status(format!("To draw on an earlier scan, click its row under lesion {id} first. The rows come with Track.").into());
            return;
        };
        view.trace = Some(Trace { prior, series_uid, slice, points: vec![] });
        draw_to(&ui, &mut view, x, y);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_outline_moved(move |x, y| draw_to(&weak.unwrap(), &mut state.borrow_mut(), x, y));

    let weak = ui.as_weak();
    let state = view.clone();
    let sender = send.clone();
    ui.on_outline_done(move || {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        let (Some(trace), Some(id)) = (view.trace.take(), view.outlining) else { return };
        ui.set_outline_line("".into());
        ui.set_prior_outline_line("".into());
        if hand::area(&trace.points) < 4.0 {
            ui.set_status(format!("That was a click. Hold the left button and draw all the way around lesion {id}.").into());
            return;
        }
        let Some(point) = view.lesions.iter().find(|l| l.id == id).map(|l| l.point) else { return };
        let Some(scan) = view.patient.iter().find(|s| s.series_uid == trace.series_uid).cloned() else { return };
        stop_drawing(&ui, &mut view);
        ui.set_status(format!("Measuring lesion {id} inside your outline…").into());
        panel(&ui, &view);
        spawn(&sender, &ui.as_weak(), move |deliver| {
            let Trace { slice, points, .. } = trace;
            let measured = service::measure_drawn(&scan, slice, &points);
            let drawn = measured.map(|measured| Drawn { lesion: id, scan: scan.series_uid.clone(), slice, points, measured });
            deliver(Loaded::Outlined(scan.series_uid, id, point, drawn));
        });
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_remove_drawing(move |c, r| {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        let Some(id) = view.lesions.get(c as usize).map(|l| l.id) else { return };
        // a card without rows only shows the current scan
        let row = view.track.as_ref().and_then(|t| t.lesions.get(c as usize)?.measurements.get(r as usize));
        let date = row.map_or(&view.patient[0].study_date, |m| &m.date).clone();
        let Some(uid) = view.patient.iter().find(|s| s.study_date == date).map(|s| s.series_uid.clone()) else { return };
        view.drawn.retain(|d| d.lesion != id || d.scan != uid);
        ui.set_status(format!("Drawing removed. Lesion {id} on {} is back to Argus's own result.", pretty_date(&date)).into());
        drawings_changed(&ui, &mut view);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_measured(move |x1, y1, x2, y2| {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        let Some(current) = &view.current else { return };
        // flipping doesn't change a length
        let [_, row_mm, column_mm] = current.geometry.spacing;
        let mm = (((x2 - x1) as f64 * column_mm).powi(2) + ((y2 - y1) as f64 * row_mm).powi(2)).sqrt();
        let (scan, slice) = (view.patient[0].series_uid.clone(), view.slice);
        view.rulers.push(Ruler { scan, slice, a: [x1, y1], b: [x2, y2], mm });
        ui.set_status(format!("{mm:.1} mm. Delete removes the last ruler on this slice.").into());
        persist(&ui, &view);
        show(&ui, &view);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_delete_ruler(move || {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        let (scan, slice) = (view.patient.first().map(|s| s.series_uid.clone()), view.slice);
        let Some(last) = view.rulers.iter().rposition(|r| Some(&r.scan) == scan.as_ref() && r.slice == slice) else { return };
        view.rulers.remove(last);
        ui.set_status("Ruler deleted.".into());
        persist(&ui, &view);
        show(&ui, &view);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_pick_preset(move |i| {
        let mut view = state.borrow_mut();
        let Some(window) = PRESETS.get(i as usize) else { return };
        view.window = *window;
        show(&weak.unwrap(), &view);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_toggle_margins(move || {
        let mut view = state.borrow_mut();
        view.margins = !view.margins;
        let ui = weak.unwrap();
        ui.set_margins(view.margins);
        show(&ui, &view);
        // which lesions have none is on their cards
        panel(&ui, &view);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_toggle_isodose(move || {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        view.isodose = !view.isodose;
        dose_panel(&ui, &view);
        show(&ui, &view);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_dose_edited(move |text| {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        let Some(shown) = view.dose.as_mut() else { return };
        shown.prescribed = dose::prescribed(&text);
        dose_panel(&ui, &view);
        show(&ui, &view);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_dose_left(move || {
        // left empty, or with no dose in it: show the one in use
        if let Some(shown) = state.borrow().dose.as_ref().filter(|shown| shown.prescribed.is_none()) {
            weak.unwrap().set_dose_text(format!("{:.1}", shown.highest).into());
        }
    });

    let weak = ui.as_weak();
    let state = view.clone();
    let sender = send.clone();
    ui.on_margins_edited(move |ctv, ptv| {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        change_margins(&ui, &mut view, [[ctv as f64; 6], [ptv as f64; 6]], &sender);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    let sender = send.clone();
    ui.on_margin_edited(move |ring, direction, mm| {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        let mut margins = view.margins_mm;
        margins[ring as usize][direction as usize] = mm as f64;
        change_margins(&ui, &mut view, margins, &sender);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    let sender = send.clone();
    ui.on_toggle_each_way(move || {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        let each_way = !ui.get_each_way();
        ui.set_each_way(each_way);
        // back to one number: all six become the one shown
        let margins = [[ui.get_ctv_margin() as f64; 6], [ui.get_ptv_margin() as f64; 6]];
        if !each_way && margins != view.margins_mm {
            change_margins(&ui, &mut view, margins, &sender);
        }
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_probe(move |which, x, y| {
        let mut view = state.borrow_mut();
        let which = (which as usize).min(1);
        view.probes[which] = Some((x, y));
        let text = probe_text(&view, which);
        let ui = weak.unwrap();
        if which == 0 { ui.set_probe_text(text.into()) } else { ui.set_prior_probe_text(text.into()) }
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_probe_left(move |which| {
        let which = (which as usize).min(1);
        state.borrow_mut().probes[which] = None;
        let ui = weak.unwrap();
        if which == 0 { ui.set_probe_text("".into()) } else { ui.set_prior_probe_text("".into()) }
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_stop_tools(move || {
        let mut view = state.borrow_mut();
        view.marking = false;
        view.measuring = false;
        let ui = weak.unwrap();
        ui.set_marking(false);
        ui.set_measuring(false);
        stop_drawing(&ui, &mut view);
        panel(&ui, &view);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    let sender = send.clone();
    ui.on_track(move || {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        if view.lesions.is_empty() || view.patient.len() < 2 || view.tracking.is_some() {
            return;
        }
        // tracking follows what is on this scan, so each one has to be there
        if !view.lost.is_empty() {
            ui.set_status(lost_text(&view.lost).into());
            return;
        }
        view.generation += 1;
        view.tracking = Some("starting".into());
        view.marking = false;
        ui.set_marking(false);
        stop_drawing(&ui, &mut view);
        let generation = view.generation;
        let (current, priors, points) = (view.patient[0].clone(), view.patient[1..].to_vec(), view.lesions.iter().map(|l| l.point).collect::<Vec<_>>());
        // by place in `points`: the service doesn't know our numbers
        let by_hand: Vec<usize> = (0..view.lesions.len()).filter(|i| view.by_hand(view.lesions[*i].id).is_some()).collect();
        ui.set_status("Tracking. Each earlier scan not yet aligned takes 1-2 minutes.".into());
        panel(&ui, &view);
        spawn(&sender, &ui.as_weak(), move |deliver| {
            let result = service::track(&current, &priors, &points, &by_hand, |stage| {
                deliver(Loaded::TrackStage(generation, track_stage(stage)))
            });
            deliver(Loaded::Track(generation, result));
        });
    });

    let weak = ui.as_weak();
    let state = view.clone();
    let sender = send.clone();
    ui.on_check(move |c, r| {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        let Some(m) = view.track.as_ref().and_then(|t| t.lesions.get(c as usize)?.measurements.get(r as usize)).cloned()
        else {
            return;
        };
        let (c, r) = (c as usize, r as usize);
        let label = view.track.as_ref().map(|t| store::label(&view.lesions, t.lesions[c].id)).unwrap_or_default();
        let what = match (&m.outline, m.seen) {
            (_, false) if m.unmeasured => format!("not measured. {}. Draw around it to give it a size.", m.reason),
            (_, false) => format!("not seen. {}", m.reason),
            (Some(_), true) if m.by_hand => "the outline is what you drew, the white line its long axis.".into(),
            (Some(_), true) => "the outline is what was measured, the white line its long axis.".into(),
            (None, true) => "measured around the ring.".into(),
        };
        ui.set_status(format!("{label} on {}: {what}", pretty_date(&m.date)).into());

        // the current scan: just go to the slice
        if m.date == view.patient[0].study_date {
            if view.check.is_some() {
                leave_check(&ui, &mut view);
            }
            if let Some(slice) = view.current.as_ref().and_then(|v| slice_of(&m, v)) {
                view.slice = slice;
            }
            show(&ui, &view);
            return;
        }

        let Some(scan) = view.patient.iter().find(|s| s.study_date == m.date).cloned() else { return };
        let slice = view.natives.get(&scan.series_uid).and_then(|v| slice_of(&m, v));
        view.check = Some(Check { lesion: c, row: r, series_uid: scan.series_uid.clone(), slice });
        ui.set_comparing(true);
        ui.set_prior_title(format!("{label} as measured").into());
        ui.set_prior_date(pretty_date(&m.date).into());
        ui.set_prior_note("Its own scan, not aligned".into());
        if slice.is_some() {
            ui.set_prior_message("".into());
            show(&ui, &view);
        } else {
            ui.set_prior_slice(Image::default());
            ui.set_prior_slice_text("".into());
            ui.set_prior_markers(model(vec![]));
            ui.set_prior_message("Loading…".into());
            spawn(&sender, &ui.as_weak(), move |deliver| {
                let result = service::volume(&scan.study_uid, &scan.series_uid);
                deliver(Loaded::Native(scan.series_uid, result));
            });
        }
    });

    let weak = ui.as_weak();
    let state = view.clone();
    let sender = send.clone();
    ui.on_open_patient(move |i| {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        let Some(id) = patient_ids(&view).get(i as usize).cloned() else { return };
        open_patient(&ui, &mut view, &id, None, &sender);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    let sender = send.clone();
    ui.on_pick_scan(move |i| {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        let i = i as usize;
        if view.check.is_some() {
            leave_check(&ui, &mut view);
            show(&ui, &view);
        }
        // the newest scan is always the current one
        if i == 0 || view.compare == Some(i) || i >= view.patient.len() {
            return;
        }
        start_compare(&ui, &mut view, i, &sender);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    let sender = send.clone();
    ui.on_pick_series(move |i, s| {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        let i = i as usize;
        let Some(scan) = view.series.get(i).and_then(|visit| visit.get(s as usize)).cloned() else { return };
        if view.patient[i].series_uid == scan.series_uid {
            return;
        }
        if i == 0 {
            // everything is on the current scan, so this opens the patient anew
            open_patient(&ui, &mut view, &scan.patient_id, Some(scan.series_uid.as_str()), &sender);
            persist(&ui, &view);
            return;
        }
        // the result was measured on the other series
        let again = view.track.take().is_some() || view.tracking.is_some();
        if view.tracking.take().is_some() {
            view.generation += 1;
        }
        let text = format!(
            "The scan of {} is now {}.{}",
            pretty_date(&scan.study_date),
            protocol::detail(&scan),
            if again { " Track again to measure on it." } else { "" }
        );
        view.patient[i] = scan;
        persist(&ui, &view);
        start_compare(&ui, &mut view, i, &sender);
        ui.set_status(text.into());
        show(&ui, &view);
        panel(&ui, &view);
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_back(move || {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        view.patient.clear();
        view.series.clear();
        view.current = None;
        view.invalidate_dose();
        view.natives.clear();
        reset_lesions(&ui, &mut view);
        close_compare(&ui, &mut view);
        ui.set_patient_open(false);
        ui.set_slice(Image::default());
        ui.set_markers(model(vec![]));
        ui.set_slice_text("".into());
        ui.set_window_text("".into());
        ui.set_date("".into());
        ui.set_status("".into());
        ui.set_message("Pick a patient on the left".into());
    });

    let weak = ui.as_weak();
    let state = view.clone();
    let sender = send.clone();
    ui.on_import_scans(move || {
        let ui = weak.unwrap();
        let mut view = state.borrow_mut();
        if view.importing {
            return;
        }
        view.importing = true;
        ui.set_importing(true);
        ui.set_status("Pick the folder with the CT scans. Everything in it is anonymised before it is stored.".into());
        let owner = ui
            .window()
            .with_winit_window(|w| match w.window_handle().map(|h| h.as_raw()) {
                Ok(RawWindowHandle::Win32(h)) => h.hwnd.get(),
                _ => 0,
            })
            .unwrap_or(0);
        spawn(&sender, &ui.as_weak(), move |deliver| {
            let Some(folder) = folder::pick(owner, "Folder with the CT scans to import") else {
                deliver(Loaded::Imported(Ok(None)));
                return;
            };
            deliver(Loaded::ImportStage("starting".into()));
            let imported = service::import(&folder, |stage| deliver(Loaded::ImportStage(stage.into())));
            if imported.is_ok() {
                deliver(Loaded::Scans(service::scans()));
            }
            deliver(Loaded::Imported(imported.map(Some)));
        });
    });

    let weak = ui.as_weak();
    let state = view.clone();
    let sender = send.clone();
    ui.on_loaded(move || {
        let ui = weak.unwrap();
        while let Ok(loaded) = received.try_recv() {
            let mut view = state.borrow_mut();
            let current_uid = view.patient.first().map(|s| s.series_uid.clone());
            let prior_uid = view.compare.map(|i| view.patient[i].series_uid.clone());
            match loaded {
                Loaded::Scans(Ok(scans)) => {
                    view.scans = scans;
                    show_patients(&ui, &view);
                    if view.patient.is_empty() {
                        ui.set_message("Pick a patient on the left".into());
                    }
                }
                Loaded::ImportStage(stage) => ui.set_status(import::stage(&stage).into()),
                Loaded::Imported(result) => {
                    view.importing = false;
                    ui.set_importing(false);
                    match result {
                        Ok(Some(imported)) => ui.set_status(import::text(&imported).into()),
                        Ok(None) => ui.set_status("".into()),
                        Err(e) => ui.set_status(format!("Import failed: {e:#}").into()),
                    }
                }
                Loaded::Starting(stage) => ui.set_message(stage.into()),
                Loaded::Scans(Err(e)) => {
                    ui.set_message(format!("Argus could not start. {e:#}").into());
                }
                Loaded::Current(uid, result) => {
                    if current_uid.as_ref() != Some(&uid) {
                        continue;
                    }
                    match result {
                        Ok(volume) => {
                            ui.set_message("".into());
                            view.slice = volume.slices() / 2;
                            view.current = Some(volume);
                            view.invalidate_dose();
                            let (id, scan) = (view.dose_request_id, view.patient[0].clone());
                            spawn(&sender, &ui.as_weak(), move |deliver| {
                                deliver(Loaded::DoseLoaded(id, service::dose(&scan.study_uid, &scan.series_uid)));
                            });
                            // lesions restored from last time get their outlines back
                            let lesions = view.lesions.clone();
                            measure(&view, lesions, &sender, &ui.as_weak());
                            show(&ui, &view);
                            panel(&ui, &view);
                        }
                        Err(error) => ui.set_message(format!("Could not open this scan: {error}").into()),
                    }
                }
                Loaded::PriorStage(uid, stage) => {
                    if prior_uid.as_ref() == Some(&uid) && view.prior.is_none() && view.check.is_none() {
                        ui.set_prior_message(register_stage(&stage).into());
                    }
                }
                Loaded::Prior(uid, result) => {
                    if prior_uid.as_ref() != Some(&uid) {
                        continue;
                    }
                    let in_check = view.check.is_some();
                    match result {
                        Ok(prior) => {
                            let fits = view.current.as_ref().is_none_or(|c| c.geometry.shape == prior.geometry.shape);
                            if !fits {
                                ui.set_prior_message("The aligned copy does not match the current scan.".into());
                                continue;
                            }
                            view.prior = Some(prior);
                            if !in_check {
                                ui.set_prior_message("".into());
                                ui.set_prior_note("Aligned to current".into());
                                show(&ui, &view);
                            }
                        }
                        Err(error) if !in_check => ui.set_prior_message(format!("Could not align this scan: {error}").into()),
                        Err(_) => {}
                    }
                }
                Loaded::TrackStage(generation, stage) => {
                    if generation == view.generation && view.tracking.is_some() {
                        view.tracking = Some(stage);
                        panel(&ui, &view);
                    }
                }
                Loaded::Track(generation, result) => {
                    if generation != view.generation {
                        continue;
                    }
                    view.tracking = None;
                    match result {
                        Ok(mut track) => {
                            // the service numbers them in order; ours may have gaps
                            for (tracked, lesion) in track.lesions.iter_mut().zip(&view.lesions) {
                                tracked.id = lesion.id;
                            }
                            hand::apply(&mut track, &view.drawn, &view.patient);
                            let seen_now = track.lesions.iter().filter(|l| l.at(&view.patient[0].study_date).is_some()).count();
                            let unclear = track.lesions.iter().any(|l| l.measurements.iter().any(Measurement::unclear));
                            let unmeasured = track.lesions.iter().any(|l| l.unmeasured());
                            ui.set_status(
                                format!(
                                    "Tracked {} through {}, {} measured on the current scan. Click a row to see it.{}{}",
                                    plural(track.lesions.len(), "lesion"),
                                    plural(track.dates.len(), "scan"),
                                    seen_now,
                                    if unclear { " Where a size has a ?, Argus can't tell where the lesion ends, so it shows no change." } else { "" },
                                    if unmeasured { " Where it says not measured, click the row and draw around the lesion." } else { "" }
                                )
                                .into(),
                            );
                            view.track = Some(track);
                            persist(&ui, &view);
                        }
                        Err(error) => {
                            let stuck = view.lesions.iter().filter(|l| view.by_hand(l.id).is_none() && matches!(view.measured.get(&l.id), Some(Err(_))));
                            let stuck: Vec<String> = stuck.map(|l| format!("lesion {}", l.id)).collect();
                            let why = if stuck.is_empty() {
                                String::new()
                            } else {
                                format!(". Not measured on this scan: {}. Draw around it or delete it, then track again.", stuck.join(", "))
                            };
                            ui.set_status(format!("Tracking failed: {error}{why}").into());
                        }
                    }
                    show(&ui, &view);
                    panel(&ui, &view);
                }
                Loaded::Placed(generation, result) => {
                    if generation != view.generation {
                        continue;
                    }
                    let Some(Unplaced { mut lesions, .. }) = view.unplaced.take() else { continue };
                    match result {
                        Ok(places) => {
                            for (lesion, place) in lesions.iter_mut().zip(places) {
                                lesion.point = place.point;
                                if !place.found {
                                    view.lost.push(lesion.id);
                                }
                            }
                            let found = lesions.len() - view.lost.len();
                            view.lesions = lesions;
                            ui.set_status(
                                match (found, view.lost.is_empty()) {
                                    (0, _) => lost_text(&view.lost),
                                    (_, true) => format!("Found {} on this scan. Check each outline, then track.", plural(found, "lesion")),
                                    (_, false) => format!("Found {}. {}", plural(found, "lesion"), lost_text(&view.lost)),
                                }
                                .into(),
                            );
                            persist(&ui, &view);
                            // otherwise they are measured when the scan arrives
                            if view.current.is_some() {
                                measure(&view, view.lesions.clone(), &sender, &ui.as_weak());
                            }
                        }
                        Err(error) => {
                            ui.set_status(
                                format!("Could not find the lesions from last time on this scan: {error}. Mark them again, or open the patient again to retry.").into(),
                            );
                            // still in the file until new ones are marked
                            view.unplaced = Some(Unplaced { lesions, scan: None });
                        }
                    }
                    show(&ui, &view);
                    panel(&ui, &view);
                }
                Loaded::Measured(uid, id, point, result) => {
                    // a lesion deleted since, or its number given to a new one
                    if current_uid.as_ref() != Some(&uid) || !view.lesions.iter().any(|l| l.id == id && l.point == point) {
                        continue;
                    }

                    // margins changed since: only the last round lands
                    if result.as_ref().is_ok_and(|m| m.margins_mm != view.margins_mm) {
                        continue;
                    }
                    match &result {
                        Ok(m) if view.announce == Some(id) => ui.set_status(
                            format!(
                                "Lesion {id}: {} × {:.1} mm. {}",
                                long_axis_text(m.long_axis_mm, m.spread.as_ref()),
                                m.short_axis_mm,
                                if m.spread.as_ref().is_some_and(|s| s.unclear) {
                                    "Argus can't tell where it ends, so the size can be wrong. Check the outline."
                                } else {
                                    "The outline is what was measured, the white line its long axis."
                                },
                            )
                            .into(),
                        ),
                        Ok(_) => {}
                        // its size comes from the drawing
                        Err(_) if view.by_hand(id).is_some() => {}
                        Err(e) => ui.set_status(format!("Lesion {id} could not be measured: {e}. Draw around it to give it a size.").into()),
                    }
                    if view.announce == Some(id) {
                        view.announce = None;
                    }
                    view.measured.insert(id, result.map_err(|e| format!("{e:#}")));
                    show(&ui, &view);
                    panel(&ui, &view);
                }
                Loaded::Outlined(uid, id, point, result) => {
                    // another patient by now, or the lesion was deleted
                    if !view.patient.iter().any(|s| s.series_uid == uid) || !view.lesions.iter().any(|l| l.id == id && l.point == point) {
                        continue;
                    }
                    match result {
                        Ok(drawn) => {
                            let m = &drawn.measured;
                            let hu = m.mean_hu.map(|hu| format!(", average {}", timeline::hu_text(hu))).unwrap_or_default();
                            ui.set_status(
                                format!(
                                    "Lesion {id} inside your outline on {}: {:.1} × {:.1} mm{hu}. It is one slice, so there is no volume.",
                                    pretty_date(&m.date),
                                    m.long_axis_mm,
                                    m.short_axis_mm,
                                )
                                .into(),
                            );
                            hand::keep(&mut view.drawn, drawn);
                            drawings_changed(&ui, &mut view);
                        }
                        Err(e) => ui.set_status(format!("Lesion {id} could not be measured inside your outline: {e:#}").into()),
                    }
                }
                Loaded::Native(uid, result) => {
                    match result {
                        Ok(volume) => {
                            view.natives.insert(uid.clone(), volume);
                        }
                        Err(error) => {
                            if view.check.as_ref().is_some_and(|c| c.series_uid == uid) {
                                ui.set_prior_message(format!("Could not open this scan: {error}").into());
                            }
                            continue;
                        }
                    }
                    // now the scan is here, find the slice to show
                    let View { check, natives, track, .. } = &mut *view;
                    if let (Some(check), Some(track)) = (check.as_mut(), track.as_ref()) {
                        if check.series_uid == uid && check.slice.is_none() {
                            let m = &track.lesions[check.lesion].measurements[check.row];
                            check.slice = natives.get(&uid).and_then(|v| slice_of(m, v));
                            ui.set_prior_message(
                                if check.slice.is_some() { "" } else { "Nothing to show: no point or outline." }.into(),
                            );
                        }
                    }
                    show(&ui, &view);
                }
                Loaded::DoseLoaded(request_id, result) => {
                    if request_id != view.dose_request_id {
                        continue;
                    }
                    match result {
                        Ok(Some((dose, from))) => {
                            let shown = ShownDose::new(dose, from);
                            ui.set_dose_text(format!("{:.1}", shown.highest).into());
                            view.dose = Some(shown);
                            ui.set_status("This scan has a dose from its plan. The mouse shows its Gy next to the HU, and Show dose draws its lines.".into());
                            dose_panel(&ui, &view);
                            // the lines may still be on from the patient before
                            show(&ui, &view);
                        }
                        Ok(None) => {}
                        Err(error) => ui.set_status(format!("This scan's dose can't be shown: {error:#}").into()),
                    }
                }
            }
        }
    });

    let weak = ui.as_weak();
    let state = view.clone();
    ui.on_copy_summary(move || {
        let ui = weak.unwrap();
        let view = state.borrow();
        let (Some(track), Some(current)) = (&view.track, view.patient.first()) else { return };
        let notes: Vec<String> = protocol::notes(&view.patient).into_iter().map(|n| n.text).collect();
        let text = summary(track, &current.patient_id, &current.study_date, &|id| store::label(&view.lesions, id), &notes);
        let status = match copy(&text) {
            Ok(()) => "Summary copied. Paste it into the report and check each number against its outline.".to_string(),
            Err(e) => format!("Could not copy the summary: {e}"),
        };
        ui.set_status(status.into());
    });

    ui.on_van_herk(|systematic, random| van_herk_text(&systematic, &random).into());

    ui.set_version(env!("CARGO_PKG_VERSION").into());
    ui.set_margins_label(margins_label(&view.borrow().margins_mm).into());
    ui.set_ctv_each(view.borrow().margin_cells[0].clone().into());
    ui.set_ptv_each(view.borrow().margin_cells[1].clone().into());
    ui.set_message("Loading…".into());
    let weak = ui.as_weak();
    spawn(&send, &weak, |deliver| {
        let started = launch::ensure(|stage| deliver(Loaded::Starting(stage.into())));
        deliver(Loaded::Scans(started.and_then(|()| service::scans())));
    });

    ui.run()?;
    launch::stop();
    Ok(())
}

impl View {
    /// The lesions being looked for on the current scan, and the scan they were marked on.
    fn placing(&self) -> Option<(&[Lesion], &Scan)> {
        let unplaced = self.unplaced.as_ref()?;
        Some((unplaced.lesions.as_slice(), unplaced.scan.as_ref()?))
    }

    /// a lesion's drawing on the current scan
    fn by_hand(&self, lesion: usize) -> Option<&Drawn> {
        hand::find(&self.drawn, lesion, &self.patient.first()?.series_uid)
    }

    /// what its card says about that drawing
    fn hand_note(&self, lesion: usize) -> &'static str {
        match (self.by_hand(lesion), self.margins) {
            (None, _) => "",
            (_, true) => "By hand, no margins",
            _ => "By hand",
        }
    }

    /// a scan that can be drawn on: the current one, or an earlier one opened from its row
    fn volume_of(&self, series_uid: &str) -> Option<&Volume> {
        let current = self.patient.first().is_some_and(|s| s.series_uid == series_uid);
        if current { self.current.as_ref() } else { self.natives.get(series_uid) }
    }

    fn invalidate_dose(&mut self) {
        self.dose = None;
        self.dose_request_id += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use service::Contour;

    #[test]
    fn the_gy_is_read_at_the_same_pixel_as_the_hu() {
        let grid = |origin, orientation| Geometry { shape: [3, 4, 4], spacing: [3.0, 2.0, 2.0], origin, orientation };
        let upright = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        // 100 a slice, 10 a row, 1 a column
        let gy = (0..48).map(|i| ((i / 16) * 100 + (i / 4 % 4) * 10 + i % 4) as f32).collect();
        let dose = Dose { geometry: grid([0.0, 0.0, 0.0], upright), gy };

        let ct = Volume::from_bytes(grid([0.0, 0.0, 0.0], upright), &[0; 96]).unwrap();
        assert_eq!(dose_at(&dose, &ct, 1, 2.5, 3.2), Some(132.0));

        // stored turned and shown the right way round: the same spot in the patient
        let turned = Volume::from_bytes(grid([6.0, 6.0, 0.0], [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0]), &[0; 96]).unwrap();
        assert_eq!(dose_at(&dose, &turned, 1, 2.5, 3.2), Some(132.0));
    }

    /// 1 gy more every column, and 10 more every slice
    fn rising() -> ShownDose {
        let geometry = Geometry { shape: [2, 2, 101], spacing: [3.0, 1.0, 1.0], origin: [0.0; 3], orientation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0] };
        let gy = (0..404).map(|i| (i / 202 * 10 + i % 101) as f32).collect();
        ShownDose::new(Dose { geometry, gy }, String::new())
    }

    #[test]
    fn isodose_lines_land_where_the_dose_is() {
        for (origin, orientation) in [([0.0; 3], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]), ([100.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0])] {
            let ct = Volume::from_bytes(Geometry { shape: [2, 2, 101], spacing: [3.0, 1.0, 1.0], origin, orientation }, &[0; 808]).unwrap();
            let mut shown = rising();
            shown.prescribed = Some(100.0);
            // back to the first slice at the end: the kept plane must follow
            for (slice, more) in [(0, 0), (1, 10), (0, 0)] {
                let before = ct.render(slice, Window::SOFT_TISSUE);
                let mut after = before.clone();
                paint_dose(&mut after, &ct, &shown, slice);
                for (percent, c) in dose::LEVELS {
                    let column = percent as usize - more;
                    assert_eq!(after[column * 4..column * 4 + 3], c, "{percent} % on slice {slice}");
                }
                let painted = before.chunks(4).zip(after.chunks(4)).filter(|(b, a)| b != a).count();
                assert_eq!(painted, 8, "four lines, two rows");
            }
        }
    }

    #[test]
    fn the_highest_dose_stands_in_until_one_is_typed() {
        let mut shown = rising();
        assert_eq!(shown.gy(50.0), 55.0);
        assert!(dose_note(&shown).starts_with("100 % is now the highest dose in the file, 110.0 Gy."));
        shown.prescribed = dose::prescribed("60");
        assert_eq!(shown.gy(50.0), 30.0);
        assert_eq!(dose_note(&shown), "The highest dose in the file is 110.0 Gy.");
    }

    use volume::Geometry;

    fn volume(orientation: [f64; 6]) -> Volume {
        let geometry = Geometry { shape: [1, 2, 3], spacing: [1.0; 3], origin: [0.0; 3], orientation };
        let bytes: Vec<u8> = (0..6i16).flat_map(|i| (i * 100).to_le_bytes()).collect();
        Volume::from_bytes(geometry, &bytes).unwrap()
    }

    /// The pixel `render` draws a voxel on, found by its grey.
    fn drawn_at(v: &Volume, row: usize, column: usize) -> usize {
        let hu = (row * 3 + column) as f64 * 100.0;
        let rgba = v.render(0, Window { center: 250.0, width: 500.0 });
        let grey = Window { center: 250.0, width: 500.0 }.grey(hu as i16);
        rgba.chunks(4).position(|p| p[0] == grey).unwrap()
    }

    #[test]
    fn outline_lands_on_its_voxel() {
        for orientation in [[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0]] {
            let v = volume(orientation);
            let outline = Outline { slice: 0, edge: vec![[0, 2]], long_axis: vec![] };
            let mut rgba = v.render(0, Window { center: 250.0, width: 500.0 });
            paint(&mut rgba, &v, &outline, 0, [1, 2, 3]);
            let painted = rgba.chunks(4).position(|p| p[..3] == [1, 2, 3]).unwrap();
            assert_eq!(painted, drawn_at(&v, 0, 2));
        }
    }

    #[test]
    fn other_slices_are_left_alone() {
        let v = volume([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let outline = Outline { slice: 5, edge: vec![[0, 0]], long_axis: vec![[0, 0], [1, 2]] };
        let before = v.render(0, Window::SOFT_TISSUE);
        let mut after = before.clone();
        paint(&mut after, &v, &outline, 0, [1, 2, 3]);
        assert_eq!(before, after);
    }

    #[test]
    fn an_outlined_lesion_loses_its_ring() {
        let v = volume([-1.0, 0.0, 0.0, 0.0, -1.0, 0.0]);
        let outline = Outline { slice: 0, edge: vec![[0, 1], [1, 2]], long_axis: vec![] };
        let point = [(0, [-1.0, -1.0, 0.0])];
        let ring = markers(&v, &point, 0, &[]).row_data(0).unwrap();
        let outlined = markers(&v, &point, 0, &[(0, &outline)]).row_data(0).unwrap();
        assert!(ring.ring && !outlined.ring);
        // flipped, the outline's top right is row 0, column 1
        assert_eq!((outlined.x, outlined.y), (1.0, 0.0));
        // marked 20 slices away: only an outline keeps its number here
        let far = [(0, [-1.0, -1.0, 20.0])];
        assert!(markers(&v, &far, 0, &[]).row_data(0).is_none());
        assert!(markers(&v, &far, 0, &[(0, &outline)]).row_data(0).is_some_and(|m| m.near));
    }

    #[test]
    fn a_click_on_a_marked_lesion_finds_it() {
        // a ring around (5, 5) on slice 2, and a 10 mm margin as a square around that
        let gtv = vec![[3, 5], [7, 5], [5, 3], [5, 7], [4, 4], [4, 6], [6, 4], [6, 6]];
        let square = (0..=10).flat_map(|i| [[0, i], [10, i], [i, 0], [i, 10]]).collect();
        let contours = vec![Contour { ring: "GTV".into(), slice: 2, edge: gtv }, Contour { ring: "CTV".into(), slice: 2, edge: square }];
        let m = Measured { long_axis_mm: 4.0, short_axis_mm: 4.0, mean_hu: None, outline: None, contours, spread: None, margins_mm: [[10.0; 6], [0.0; 6]] };
        let lesions = [Lesion { id: 1, name: String::new(), point: [0.0; 3] }];
        let measured = HashMap::from([(1, Ok(m))]);
        let far = [50.0; 3];
        let marked = |measured, point, at| marked_at(&lesions, measured, &[], "now", point, at);
        assert_eq!(marked(&measured, far, [2, 5, 5]), Some(1));
        assert_eq!(marked(&measured, far, [2, 4, 4]), Some(1));
        // another slice, just outside, and inside only the margin
        assert_eq!(marked(&measured, far, [3, 5, 5]), None);
        assert_eq!(marked(&measured, far, [2, 5, 8]), None);
        assert_eq!(marked(&measured, far, [2, 1, 1]), None);
        // still measuring: only its own spot
        let pending = HashMap::new();
        assert_eq!(marked(&pending, [1.0, 1.0, 0.0], [2, 5, 5]), Some(1));
        assert_eq!(marked(&pending, far, [2, 5, 5]), None);

        // drawn smaller by hand: what argus outlined doesn't count any more, on that scan
        let outline = Outline { slice: 2, edge: vec![[3, 3], [3, 4], [4, 3], [4, 4]], long_axis: vec![] };
        let measurement = Measurement { outline: Some(outline), ..Default::default() };
        let drawn = [Drawn { lesion: 1, scan: "now".into(), slice: 2, points: vec![], measured: measurement }];
        assert_eq!(marked_at(&lesions, &measured, &drawn, "now", far, [2, 4, 4]), Some(1));
        assert_eq!(marked_at(&lesions, &measured, &drawn, "now", far, [2, 6, 6]), None);
        assert_eq!(marked_at(&lesions, &measured, &drawn, "earlier", far, [2, 6, 6]), Some(1));
    }

    #[test]
    fn the_value_shown_is_the_pixel_under_the_mouse() {
        for orientation in [[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0]] {
            let v = volume(orientation);
            for (row, column) in [(0, 0), (1, 2), (0, 1)] {
                let shown = drawn_at(&v, row, column);
                let (x, y) = ((shown % 3) as f32 + 0.6, (shown / 3) as f32 + 0.2);
                assert_eq!(hu_at(&v, 0, x, y), Some((row * 3 + column) as i16 * 100));
            }
            assert_eq!(hu_at(&v, 0, 3.5, 0.0), None);
            assert_eq!(hu_at(&v, 0, -0.5, 0.0), None);
        }
    }

    #[test]
    fn a_margin_says_its_range_when_the_directions_differ() {
        assert_eq!(ring_text(0, &[10.0; 6]), "CTV +10 mm");
        assert_eq!(ring_text(1, &[10.0, 10.0, 10.0, 6.0, 10.0, 10.0]), "PTV +6–10 mm");
        assert_eq!(ring_text(1, &[0.0; 6]), "PTV +0 mm");
    }

    #[test]
    fn van_herk_margins() {
        for (systematic, random, mm) in [(1.0, 1.0, 3.2), (2.0, 3.0, 7.1), (1.5, 2.0, 5.15), (1.2, 1.7, 4.19), (1.8, 2.2, 6.04)] {
            assert!((van_herk(systematic, random) - mm).abs() < 1e-9);
        }
        assert_eq!(van_herk_text("1.8", "2.2"), "6.0");
        assert_eq!(van_herk_text(" 1,8", "2,2"), "6.0");
        for (systematic, random) in [("", ""), ("1.5", ""), ("-1", "2"), ("1.5", "x"), ("nan", "1"), ("31", "1")] {
            assert_eq!(van_herk_text(systematic, random), "–");
        }
    }

    #[test]
    fn a_patient_is_counted_in_visits() {
        let scan = |date: &str, uid: &str| -> Scan {
            serde_json::from_str(&format!(
                r#"{{"patient_id": "P1", "study_date": "{date}", "study_uid": "1", "series_uid": "{uid}", "slices": 300}}"#
            ))
            .unwrap()
        };
        let visits = visit::visits([scan("20240101", "1"), scan("20250701", "2"), scan("20250701", "3")]);
        assert_eq!(span(&visits), "2 scans · 2024-01-01 to 2025-07-01");
        assert_eq!(span(&visits[1..]), "1 scan · 2024-01-01");
        // only a visit with several series has something to pick
        assert_eq!(series_items(&visits[0], &visits[0][1]).iter().map(|s| s.used).collect::<Vec<_>>(), [false, true]);
        assert!(series_items(&visits[1], &visits[1][0]).is_empty());
    }

    #[test]
    fn dates_are_days_apart() {
        assert_eq!(days("19700101"), 0.0);
        assert_eq!(days("20240701") - days("20240101"), 182.0);
    }

    #[test]
    fn a_click_near_a_lost_lesion_is_that_lesion() {
        let lesions: Vec<Lesion> = serde_json::from_str(
            r#"[{"id": 1, "point": [0, 0, 0]}, {"id": 2, "point": [10, 0, 0]}, {"id": 4, "point": [30, 0, 0]}]"#,
        )
        .unwrap();
        // 1 is nearer, but it was found
        assert_eq!(lost_near(&lesions, &[2, 4], [2.0, 0.0, 0.0]), Some(2));
        assert_eq!(lost_near(&lesions, &[2, 4], [22.0, 0.0, 0.0]), Some(4));
        assert_eq!(lost_near(&lesions, &[2, 4], [30.0, 16.0, 0.0]), None);
        assert_eq!(lost_near(&lesions, &[], [10.0, 0.0, 0.0]), None);
    }

    #[test]
    fn lost_lesions_are_named() {
        assert!(lost_text(&[2]).starts_with("Lesion 2 was not found on this scan."));
        assert!(lost_text(&[2, 5]).starts_with("Lesions 2 and 5 were not found"));
        assert!(lost_text(&[1, 2, 5]).starts_with("Lesions 1, 2 and 5 were not found"));
    }
}
