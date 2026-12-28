# Argus

A CT viewer with an AI layer, for research. Runs locally: no telemetry, nothing
leaves the machine. Not a medical device.

Built on OHIF and Cornerstone3D, with Orthanc as the PACS and a Python service
for the models.

## What it does

- **Segmentation**: threshold or TotalSegmentator, stored back as DICOM SEG.
- **Jobs**: long runs go through a queue, with progress, cancel and a cache.
- **Similar cases**: pick an organ, get the most similar ones from other
  patients and why they match, open any of them.
- **Compare with prior**: register an older scan onto the current one so they
  scroll together, then measure how a lesion changed.
- **Lesion timeline**: mark lesions in the newest scan and follow them through
  every earlier one: sizes, a chart, and the sum of long axes. The desktop app
  adds each lesion's average HU.
- **Anomaly detection** (research): find planted liver lesions three ways and
  compare them honestly.
- **Desktop app**: lesion tracking in its own window, with an installer
  that needs no admin rights. Each measurement shows the outline it came from,
  the results copy as a summary for the report, and each patient's lesions,
  rulers and results are still there next time. When a newer scan comes in,
  the lesions are found again on it. An exam with several series is one visit,
  and which series is measured can be changed. A lesion is outlined and
  measured as soon as it is marked. Each size comes with how much it depends
  on where the edge is drawn (25.0 ± 1.1 mm), and a change smaller than that
  is greyed out. Where an outline is wrong, it can be drawn by hand on one
  slice, and Argus's own can be put back. CTV and PTV margins, set in mm, can
  be drawn around each lesion Argus outlined. Zoom buttons, pan, a ruler,
  window presets and the HU value under the mouse.

![Desktop app, three lesions tracked through four scans](screenshots/desktop-tracked.png)

![Desktop app, CTV and PTV margins around two lesions](screenshots/desktop-margins.png)

![Similar cases](screenshots/viewer-similar.png)

![Liver atlas](screenshots/liver-atlas.png)

## Results

**Similar cases.** A query is described exactly like the index: a case
described from its own files matches itself digit for digit. With a predicted
mask it still finds itself first, at 0.96-0.99 against ~0.91 for the next.

**Compare with prior**, on a made follow-up (moved, warped, lesion grown +152%):

| | error |
|---|---|
| no registration | 20.1 mm |
| rigid | 1.19 mm |
| rigid + B-spline | **1.05 mm** |
| lesion change measured | **+148%** (true +152%) |

**How sure a size is.** A test lesion measured nine ways (the edge drawn
nearer or further, the click moved 2 mm) reads 18.2-18.9 mm with a sharp
edge, and 16.6-18.9 mm with the edge blurred by 2 mm.

**Anomaly detection**, liver, 13 test scans with 13 planted lesions, tuned for
about 1 false alarm per scan:

| method | lesions found | false alarms / scan |
|---|---|---|
| threshold against the patient's own liver | **31%** | 1.2 |
| threshold against an average liver | 0% | 15 |
| atlas of 21 normal livers | 38% | 116 |

The simple per-patient threshold held up. Livers differ from each other more
than a lesion differs from its own liver, and one noisy scan sinks the atlas.

## Run it

```bash
python -m venv .venv
```

```bash
./.venv/Scripts/python.exe -m pip install -r services/ai/requirements.txt
```

PACS, in its own terminal. It says where to download Orthanc the first time
(two files, no installer, no Docker):

```bash
./.venv/Scripts/python.exe scripts/run_orthanc.py
```

OHIF is a pinned, gitignored checkout (v3.13.10, Node >= 24, pnpm 11):

```bash
git clone --depth 1 --branch v3.13.10 https://github.com/OHIF/Viewers.git viewer/Viewers
```

```bash
./.venv/Scripts/python.exe scripts/link_viewer.py
```

```bash
./.venv/Scripts/python.exe scripts/dev_viewer.py
```

AI service, in another terminal:

```bash
./.venv/Scripts/python.exe -m uvicorn app.main:app --port 8000 --app-dir services/ai
```

Viewer at <http://localhost:3000>, Orthanc at <http://localhost:8042>.

Tests:

```bash
./.venv/Scripts/python.exe -m pytest services/ai
```

Desktop app (needs Rust). It starts Orthanc and the AI service itself and
stops them when it closes; their logs go to `.tooling/logs`.

```powershell
cd desktop; cargo build --release; cd ..
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts/make_shortcut.ps1
```

Then double-click Argus on the desktop.

On a Mac, with Rust and Python 3.13. Only lesion tracking has been set up for
it:

```bash
python3.13 -m venv .venv
```

```bash
.venv/bin/python -m pip install -r services/ai/requirements-desktop.txt highdicom
```

Download [Orthanc for macOS](https://orthanc.uclouvain.be/downloads/macos/packages/universal/Orthanc-macOS-26.12.0.zip)
(338 MB), unzip it, and put `Orthanc` and `libOrthancDicomWeb.dylib` in
`.tooling/orthanc`. If macOS refuses to open them:

```bash
xattr -d com.apple.quarantine .tooling/orthanc/*
```

```bash
cd desktop && cargo run --release
```

Installer for another computer (needs Inno Setup, and Python's embeddable zip
in `.tooling`). It carries its own Python with only what tracking needs,
Orthanc and the test cases, and installs per user:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_installer.ps1
```

The result is `dist/Argus-Setup-<version>.exe`. Installing it over an older
Argus keeps the scans already there, and uninstalling asks before deleting them.

## Known gaps

- Follow-ups and anomaly lesions are synthetic; no real longitudinal pairs yet.
- Lesion size is reliable when the lesion stands out from the noise; faint ones
  can leak into the liver and read too big. Up to about 11 cm; when Argus can't
  tell where one ends, its size gets a "?" and no change is shown.
- Anomaly detection covers the liver, portal venous phase only.
- Everything runs on CPU here; TotalSegmentator takes ~2 minutes a scan.
- Interactive segmentation waits on a GPU with ~10 GB.
- Orthanc has auth and CORS off and is bound to localhost only. Unbind it and
  auth goes back on in the same change.

## Credits

- CT data: the TotalSegmentator dataset, v2.0.1, CC BY 4.0. Wasserthal et al.,
  [Radiology: AI 2023](https://doi.org/10.1148/ryai.230024). The feature index, phase labels, pool,
  planted-lesion recipes and screenshots are derived from it.
- Segmentation and contrast phase: [TotalSegmentator](https://github.com/wasserth/TotalSegmentator).
- Image features: [DINOv2](https://github.com/facebookresearch/dinov2) via timm.
- Viewer: [OHIF](https://github.com/OHIF/Viewers) and Cornerstone3D. PACS: [Orthanc](https://www.orthanc-server.com/).
- Desktop window: [Slint](https://slint.dev) under its royalty-free licence,
  with code from eov by Thomas Havlik (MIT, `desktop/LICENSE-eov-MIT`).
